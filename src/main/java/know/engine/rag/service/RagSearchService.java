package know.engine.rag.service;

import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.openai.OpenAiEmbeddingModel;
import dev.langchain4j.rag.content.Content;
import dev.langchain4j.rag.content.ContentMetadata;
import dev.langchain4j.rag.query.Query;
import dev.langchain4j.rag.query.transformer.QueryTransformer;
import dev.langchain4j.store.embedding.elasticsearch.ElasticsearchConfigurationFullText;
import dev.langchain4j.store.embedding.elasticsearch.ElasticsearchConfigurationKnn;
import jakarta.annotation.PostConstruct;
import know.engine.ai.constant.PromptResources;
import know.engine.ai.prompt.PromptService;
import know.engine.chat.constant.RetrievalSource;
import know.engine.document.service.SegmentService;
import know.engine.rag.KnowEngineElasticsearchContentRetriever;
import know.engine.rag.KnowEngineQueryTransformer;
import know.engine.rag.KnowEngineReRankingContentAggregator;
import know.engine.rag.reranker.BgeScoringModel;
import know.engine.rag.util.RetrievalSourceUtil;
import lombok.extern.slf4j.Slf4j;
import org.elasticsearch.client.RestClient;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.beans.factory.annotation.Qualifier;
import org.springframework.stereotype.Service;

import java.util.ArrayList;
import java.util.Collection;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import static know.engine.rag.config.ElasticSearchConfiguration.INDEX_NAME;
import static know.engine.rag.constant.MetadataKeyConstant.CHUNK_ID;
import static know.engine.rag.constant.MetadataKeyConstant.DOC_ID;
import static know.engine.rag.constant.MetadataKeyConstant.EMBEDDING_ID;
import static know.engine.rag.constant.MetadataKeyConstant.FILE_NAME;
import static know.engine.rag.constant.MetadataKeyConstant.PARENT_CHUNK_ID;
import static know.engine.rag.constant.MetadataKeyConstant.RETRIEVAL_SOURCE;
import static know.engine.rag.constant.MetadataKeyConstant.VERSION;

/**
 * 检索服务：与聊天链路一致的「双路召回 → RRF 融合 → BGE 重排 → 父块扩窗」。
 * <p>
 * 与 {@code ChatService.executeRagPipeline} 使用同一批组件：
 * 向量检索器 + 全文检索器（各召回 10 条）→ {@link KnowEngineReRankingContentAggregator}
 * （RRF 融合、BGE ONNX 重排、父分段扩窗）→ 返回最终 Top-K。
 * <p>
 * 可选查询改写：{@code rewrite=true} 时先经 {@link KnowEngineQueryTransformer} 用 LLM 改写查询，
 * 适合多轮对话中的指代消解；单轮独立查询建议保持关闭（省一次模型调用且避免精确词被改写）。
 */
@Slf4j
@Service
public class RagSearchService {

    /** 每路检索器召回条数（与聊天链路保持一致） */
    private static final int RETRIEVER_TOP_K = 10;
    /** 向量召回相似度下限（与聊天链路保持一致） */
    private static final double VECTOR_MIN_SCORE = 0.5;
    /** BGE 重排分数下限（与聊天链路保持一致） */
    private static final double RERANK_MIN_SCORE = -2.5;
    /** topK 上限，避免一次返回过多内容 */
    private static final int MAX_TOP_K = 20;

    @Autowired
    private OpenAiEmbeddingModel embeddingModel;

    @Autowired
    private RestClient restClient;

    @Autowired
    private SegmentService segmentService;

    @Autowired
    @Qualifier("openAiChatModel")
    private ChatModel chatModel;

    @Autowired
    private PromptService promptService;

    /** 向量检索器（KNN），启动时构建一次复用 */
    private KnowEngineElasticsearchContentRetriever embeddingRetriever;

    /** 全文检索器（match/BM25），启动时构建一次复用 */
    private KnowEngineElasticsearchContentRetriever fullTextRetriever;

    @PostConstruct
    public void init() {
        embeddingRetriever = KnowEngineElasticsearchContentRetriever.builder()
                .configuration(ElasticsearchConfigurationKnn.builder().build())
                .maxResults(RETRIEVER_TOP_K)
                .minScore(VECTOR_MIN_SCORE)
                .embeddingModel(embeddingModel)
                .restClient(restClient)
                .indexName(INDEX_NAME)
                .build();

        fullTextRetriever = KnowEngineElasticsearchContentRetriever.builder()
                .configuration(ElasticsearchConfigurationFullText.builder().build())
                .maxResults(RETRIEVER_TOP_K)
                .embeddingModel(embeddingModel)
                .restClient(restClient)
                .indexName(INDEX_NAME)
                .build();
    }

    /**
     * 增强检索：双路召回 → RRF 融合 → BGE 重排 → 父块扩窗。
     *
     * @param queryText 查询文本
     * @param topK      最终返回条数（1~{@value #MAX_TOP_K}）
     * @param rewrite   是否启用 LLM 查询改写
     * @return 响应数据（query/topK/rewrite/latencyMs/results）
     */
    public Map<String, Object> search(String queryText, int topK, boolean rewrite) {
        long start = System.currentTimeMillis();
        int effectiveTopK = Math.max(1, Math.min(topK, MAX_TOP_K));

        // 1. 可选：LLM 查询改写（无历史上下文，chatMessageId/回调传 null 关闭回写与进度）
        List<Query> queries = new ArrayList<>();
        Query baseQuery = Query.from(queryText);
        if (rewrite) {
            try {
                QueryTransformer transformer = new KnowEngineQueryTransformer(
                        chatModel,
                        promptService.getPromptTemplate(PromptResources.QUERY_REWRITE),
                        null,
                        null);
                Collection<Query> transformed = transformer.transform(baseQuery);
                if (transformed != null && !transformed.isEmpty()) {
                    queries.addAll(transformed);
                }
            } catch (Exception e) {
                log.warn("查询改写失败，使用原始查询继续检索: {}", e.getMessage());
            }
        }
        if (queries.isEmpty()) {
            queries.add(baseQuery);
        }

        // 2. 双路召回（分别打上 VECTOR / KEYWORD 来源标记）→ 聚合器 RRF + BGE 重排 + 父块扩窗
        Map<Query, Collection<List<Content>>> queryToContents = new LinkedHashMap<>();
        for (Query query : queries) {
            List<Content> vectorContents = RetrievalSourceUtil.tagContents(
                    embeddingRetriever.retrieve(query), RetrievalSource.VECTOR);
            List<Content> keywordContents = RetrievalSourceUtil.tagContents(
                    fullTextRetriever.retrieve(query), RetrievalSource.KEYWORD);
            queryToContents.put(query, List.of(vectorContents, keywordContents));
        }

        KnowEngineReRankingContentAggregator aggregator = KnowEngineReRankingContentAggregator.builder()
                .scoringModel(BgeScoringModel.getInstance())
                .minScore(RERANK_MIN_SCORE)
                .maxResults(effectiveTopK)
                .segmentService(segmentService)
                .querySelector(map -> map.keySet().iterator().next())
                .build();

        List<Content> ranked = aggregator.aggregate(queryToContents);

        // 3. 组装响应（保持原检索接口字段，并补充来源与重排分）
        List<Map<String, Object>> results = new ArrayList<>();
        for (Content content : ranked) {
            var segment = content.textSegment();
            Map<String, Object> metadata = segment.metadata().toMap();
            Map<String, Object> item = new LinkedHashMap<>();
            Object rerankScore = content.metadata().get(ContentMetadata.RERANKED_SCORE);
            item.put("score", rerankScore);
            item.put("rerankScore", rerankScore);
            item.put("source", metadata.get(RETRIEVAL_SOURCE));
            item.put("embeddingId", metadata.get(EMBEDDING_ID));
            item.put("chunkId", metadata.get(CHUNK_ID));
            item.put("docId", metadata.get(DOC_ID));
            item.put("fileName", metadata.get(FILE_NAME));
            item.put("version", metadata.get(VERSION));
            item.put("parentChunkId", metadata.get(PARENT_CHUNK_ID));
            item.put("text", segment.text());
            results.add(item);
        }

        Map<String, Object> data = new LinkedHashMap<>();
        data.put("query", queryText);
        data.put("topK", effectiveTopK);
        data.put("rewrite", rewrite);
        data.put("latencyMs", System.currentTimeMillis() - start);
        data.put("results", results);
        log.info("增强检索完成: query={}, topK={}, rewrite={}, hits={}, latency={}ms",
                queryText, effectiveTopK, rewrite, results.size(), data.get("latencyMs"));
        return data;
    }
}
