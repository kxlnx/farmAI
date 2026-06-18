package know.engine.rag.recheck;

import dev.langchain4j.data.document.Metadata;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.rag.content.Content;
import dev.langchain4j.rag.content.aggregator.ContentAggregator;
import dev.langchain4j.rag.content.retriever.ContentRetriever;
import dev.langchain4j.rag.query.Query;
import know.engine.rag.constant.MetadataKeyConstant;
import lombok.extern.slf4j.Slf4j;

import java.util.Collection;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Consumer;

/**
 * 门 2 补救聚合器：包装原有的"RRF 融合 + BGE 重排"聚合器。
 *
 * <p>行为：
 * <ol>
 *   <li>先执行原有聚合；有结果直接返回，行为与改造前完全一致；</li>
 *   <li>结果为空（门 2 判 0 条）时，从 {@link RagRecheckContext} 取原问题 / 上一轮问题，
 *       走关键词 BM25 补救检索；</li>
 *   <li>补救结果再交给一个独立的 BGE 重排聚合器打分、截断、扩窗；</li>
 *   <li>补救仍为空则抛 {@link EmptyRetrievalException}，由 ChatService 直接拒答，不再调用大模型；</li>
 *   <li>补救命中的片段写入 {@code recheck=true}，引用与日志可以据此区分来源。</li>
 * </ol>
 *
 * <p>补救只做一次，不做循环：门 2 0 条 → 补救 → 有结果生成 / 仍 0 条拒答。</p>
 */
@Slf4j
public class RecheckingContentAggregator implements ContentAggregator {

    private final ContentAggregator delegate;
    private final ContentAggregator recheckAggregator;
    private final ContentRetriever recheckRetriever;
    private final Consumer<String> progressCallback;
    private final boolean enabled;

    public RecheckingContentAggregator(ContentAggregator delegate,
                                       ContentAggregator recheckAggregator,
                                       ContentRetriever recheckRetriever,
                                       Consumer<String> progressCallback,
                                       boolean enabled) {
        this.delegate = delegate;
        this.recheckAggregator = recheckAggregator;
        this.recheckRetriever = recheckRetriever;
        this.progressCallback = progressCallback;
        this.enabled = enabled;
    }

    @Override
    public List<Content> aggregate(Map<Query, Collection<List<Content>>> queryToContents) {
        // 1. 先走原有链路：有结果立即返回，不引入任何额外开销
        List<Content> results = delegate.aggregate(queryToContents);
        if (results != null && !results.isEmpty()) {
            return results;
        }

        // 2. 门 2 判 0 条：没有请求上下文或已关闭补救时，保持原有空结果行为
        RagRecheckContext context = RagRecheckContext.get();
        if (!enabled || context == null) {
            log.info("门 2 判 0 条，补救检索未启用或无请求上下文，返回空结果");
            return List.of();
        }

        String recheckQuestion = context.recheckQuestion();
        if (recheckQuestion == null || recheckQuestion.isBlank()) {
            throw new EmptyRetrievalException("门 2 判 0 条且无可用的补救查询");
        }

        progress("[PROGRESS]:首次检索为空，正在用关键词补救检索...");
        List<Content> candidates = recheckRetriever.retrieve(Query.from(recheckQuestion));
        if (candidates == null || candidates.isEmpty()) {
            progress("[PROGRESS]:补救检索仍无结果");
            throw new EmptyRetrievalException("门 2 判 0 条，补救检索仍为空: " + recheckQuestion);
        }

        // 3. 补救结果复用同一套 BGE 重排 / minScore 过滤 / 父块扩窗
        Map<Query, Collection<List<Content>>> recheckInput = new HashMap<>();
        recheckInput.put(Query.from(recheckQuestion), List.of(candidates));
        List<Content> reranked = recheckAggregator.aggregate(recheckInput);
        if (reranked == null || reranked.isEmpty()) {
            progress("[PROGRESS]:补救结果重排后仍为空");
            throw new EmptyRetrievalException("门 2 判 0 条，补救结果重排后仍为空: " + recheckQuestion);
        }

        progress("[PROGRESS]:补救检索命中 " + reranked.size() + " 条");
        log.info("门 2 补救成功: 查询={}, 原始召回={}, 重排后={}", recheckQuestion, candidates.size(), reranked.size());
        return reranked.stream().map(RecheckingContentAggregator::tagRecheck).toList();
    }

    /** 标记补救来源：引用与阶段日志据此区分"首检命中"和"补救命中" */
    private static Content tagRecheck(Content content) {
        Metadata metadata = new Metadata(content.textSegment().metadata().toMap());
        metadata.put(MetadataKeyConstant.RECHECK, "true");
        TextSegment segment = TextSegment.from(content.textSegment().text(), metadata);
        return Content.from(segment, content.metadata());
    }

    private void progress(String message) {
        if (progressCallback != null) {
            progressCallback.accept(message);
        }
    }
}
