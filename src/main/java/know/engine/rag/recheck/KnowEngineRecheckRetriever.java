package know.engine.rag.recheck;

import co.elastic.clients.elasticsearch.core.SearchResponse;
import dev.langchain4j.data.document.Metadata;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.rag.content.Content;
import dev.langchain4j.rag.content.ContentMetadata;
import dev.langchain4j.rag.content.retriever.ContentRetriever;
import dev.langchain4j.rag.query.Query;
import dev.langchain4j.store.embedding.elasticsearch.*;
import know.engine.rag.constant.MetadataKeyConstant;
import lombok.extern.slf4j.Slf4j;
import org.elasticsearch.client.RestClient;

import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;

/**
 * 补救检索器：关键词 BM25（门 2 判 0 条时使用）。
 *
 * <p>与常规全文检索 {@code match("text", 整句)} 的区别：
 * 先把原问题 / 上一轮问题抽成 3~6 个关键词，再对每个关键词发一个 {@code match} 子句，
 * 用 {@code bool.should + minimum_should_match=1} 组合，命中任意一个关键词即可召回，
 * 不会因为整句里某个词没出现而漏掉。</p>
 *
 * <p>只走 BM25，不调用 EmbeddingModel，因此补救阶段 token 成本为 0。</p>
 */
@Slf4j
public class KnowEngineRecheckRetriever extends AbstractElasticsearchEmbeddingStore implements ContentRetriever {

    /** 至少命中 1 个关键词：不要用 AND，否则召回会过窄 */
    private static final int MINIMUM_SHOULD_MATCH = 1;

    /** 单次补救最多召回条数（后面还会过 BGE 重排截断到 5 条） */
    private final int maxResults;

    /** feature flag：关闭后补救检索直接返回空，行为退化为"0 条即拒答" */
    private final boolean enabled;

    public KnowEngineRecheckRetriever(RestClient restClient, String indexName, int maxResults, boolean enabled) {
        this.maxResults = maxResults;
        this.enabled = enabled;
        // 复用 LangChain4j 的 ES 客户端初始化逻辑：全文检索配置不依赖 embeddingModel
        this.initialize(ElasticsearchConfigurationFullText.builder().build(), restClient, indexName);
    }

    @Override
    public List<Content> retrieve(Query query) {
        if (!enabled || query == null || query.text() == null || query.text().isBlank()) {
            return List.of();
        }

        List<String> keywords = RecheckKeywordExtractor.extract(query.text());
        if (keywords.isEmpty()) {
            return List.of();
        }

        try {
            SearchResponse<Document> response = client.search(
                    s -> s.index(indexName)
                            .size(maxResults)
                            .query(q -> q.bool(b -> {
                                // 每个关键词一个 match 子句，ES analyzer 负责中文分词
                                for (String keyword : keywords) {
                                    b.should(should -> should.match(m -> m.field("text").query(keyword)));
                                }
                                b.minimumShouldMatch(String.valueOf(MINIMUM_SHOULD_MATCH));
                                return b;
                            })),
                    Document.class);

            List<Content> results = new ArrayList<>();
            response.hits().hits().forEach(hit -> Optional.ofNullable(hit.source())
                    .map(document -> document.getText() == null ? null : TextSegment.from(
                            document.getText(),
                            new Metadata(document.getMetadata())
                                    .put(ContentMetadata.SCORE.name(), hit.score())
                                    .put(ContentMetadata.EMBEDDING_ID.name(), hit.id())
                                    .put(MetadataKeyConstant.RECHECK, "true")))
                    .ifPresent(segment -> results.add(Content.from(
                            segment,
                            Map.of(
                                    ContentMetadata.SCORE, hit.score(),
                                    ContentMetadata.EMBEDDING_ID, hit.id())))));
            log.info("补救检索（关键词 BM25）命中 {} 条, keywords={}, query={}", results.size(), keywords, query.text());
            return results;
        } catch (IOException e) {
            throw new RuntimeException("补救检索失败: " + query.text(), e);
        }
    }
}
