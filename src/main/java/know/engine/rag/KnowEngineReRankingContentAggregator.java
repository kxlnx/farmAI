package know.engine.rag;

import know.engine.document.service.SegmentService;
import know.engine.common.StageLogger;
import know.engine.rag.reranker.KnowEngineDefaultContent;
import know.engine.rag.reranker.KnowEngineReciprocalRankFuser;
import know.engine.rag.util.RetrievalSourceUtil;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.scoring.ScoringModel;
import dev.langchain4j.rag.content.Content;
import dev.langchain4j.rag.content.ContentMetadata;
import dev.langchain4j.rag.content.DefaultContent;
import dev.langchain4j.rag.content.aggregator.ContentAggregator;
import dev.langchain4j.rag.query.Query;
import lombok.extern.slf4j.Slf4j;

import java.util.*;
import java.util.function.Function;
import java.util.stream.Collectors;

import static dev.langchain4j.internal.Utils.getOrDefault;
import static dev.langchain4j.internal.ValidationUtils.ensureNotNull;
import static java.util.Collections.emptyList;
import static know.engine.rag.constant.MetadataKeyConstant.CHUNK_ID;
import static know.engine.rag.constant.MetadataKeyConstant.PARENT_CHUNK_ID;
import static know.engine.rag.constant.MetadataKeyConstant.RETRIEVAL_SOURCE;

/**
 * RAG 召回结果的融合 + 重排聚合器
 *   RRF（Reciprocal Rank Fusion，倒数排名融合）：向量相似度与 BM25 分数量纲不同，不能直接比
 *       RRF 只看「排第几」，公式约为 {@code score += 1 / (k + rank)}（k 通常取 60），
 *       把多路有序列表合成一份候选集；同一片段在多路都靠前时，融合分会更高
 *   BGE 重排：RRF 只融合排名，不判断「这段文字和问题是否真相关」
 *       {@link ScoringModel}（本项目是本地 BGE ONNX 交叉编码器）对「Query + 片段」重新打分，
 *       再按 {@code minScore} 过滤、按 {@code maxResults} 截断，得到最终注入提示词的 Top-K
 *   空结果保护：若 minScore 过滤后为空，则按 RRF 顺序回退返回前 {@link #EMPTY_FILTER_FALLBACK_LIMIT} 条，
 *       并写回对应 BGE 分数（不再按 minScore 丢弃）
 *   父分段扩窗：重排选出 Top-K 后，命中子块按父块大小扩窗（短父块取全文，长父块取命中位置的邻近窗口），
 *       并施加全局字符预算；扩窗只改文本，不改 chunkId 等身份元数据
 */
@Slf4j
public class KnowEngineReRankingContentAggregator implements ContentAggregator {

    /**
     * minScore 过滤后结果为空时，按 RRF 排序回退返回的条数上限
     */
    private static final int EMPTY_FILTER_FALLBACK_LIMIT = 3;

    /** 父块不超过该字符数时，扩窗直接返回父块全文 */
    private static final int SHORT_PARENT_MAX_CHARS = 3000;
    /** 长父块扩窗时，命中子块前后各保留的字符窗口 */
    private static final int WINDOW_SIDE_CHARS = 600;
    /** 单条内容扩窗后的最大字符数 */
    private static final int PER_ITEM_MAX_CHARS = 3000;
    /** 单次请求所有扩窗内容的总字符预算 */
    private static final int TOTAL_BUDGET_CHARS = 12000;

    /** 交叉编码器，对 (Query, 片段) 打相关性分；本项目一般注入 BGE ONNX 模型 */
    private final ScoringModel scoringModel;
    /** 从多 Query 的入参 Map 中选出 BGE 打分用的那一个 Query */
    private final Function<Map<Query, Collection<List<Content>>>, Query> querySelector;
    /** BGE 分数下限；null 表示不过滤 */
    private final Double minScore;
    /** 最终返回条数上限；构造时未传则视为不截断 */
    private final Integer maxResults;
    /** 分段服务：按 parentChunkId 读取父分段全文，供重排后的扩窗使用 */
    private final SegmentService segmentService;

    public KnowEngineReRankingContentAggregator(ScoringModel scoringModel,
                                                Function<Map<Query, Collection<List<Content>>>, Query> querySelector,
                                                Double minScore,
                                                Integer maxResults,
                                                SegmentService segmentService) {
        this.scoringModel = ensureNotNull(scoringModel, "scoringModel");
        this.querySelector = ensureNotNull(querySelector, "querySelector");
        this.minScore = minScore;
        this.maxResults = getOrDefault(maxResults, Integer.MAX_VALUE);
        this.segmentService = segmentService;
    }

    public static ReRankingContentAggregatorBuilder builder() {
        return new ReRankingContentAggregatorBuilder();
    }

    /**
     * 把多路召回融合成一份候选，再用评分模型重排后返回，供后续注入 LLM 提示词
     * 入参形态 Map&lt;Query, Collection&lt;List&lt;Content&gt;&gt;&gt;：
     *   key：一次检索使用的 Query；当前流水线查询改写只产出 1 个 Query
     *   value：该 Query 下「每一路检索器各自返回的有序列表」
     *   本项目通常是 2 路：向量召回一份、关键词召回一份
     *
     * 三个阶段：
     *   选出 BGE 打分用的基准 Query
     *   多路 RRF：将各检索源有序列表一次性交给 {@link KnowEngineReciprocalRankFuser}
     *       按 {@code EMBEDDING_ID} 判等，同一 chunk 合并为一条并累加 RRF 分，同时合并检索来源
     *   BGE 重打分 → 按分降序 → minScore 过滤 → maxResults 截断；
     *       过滤为空时按 RRF 顺序回退前 {@link #EMPTY_FILTER_FALLBACK_LIMIT} 条
     *
     * @param queryToContents 检索结果；key 为 Query，value 为该 Query 下各检索源返回的 Content 列表集合
     * @return 重排并过滤后的 Content 列表；仅当 RRF 候选也为空时返回空列表，不会为 null
     */
    @Override
    public List<Content> aggregate(Map<Query, Collection<List<Content>>> queryToContents) {

        if (queryToContents.isEmpty()) {
            return emptyList();
        }

        // 1：选择重排序基准 Query（由调用方通过 querySelector 指定）
        Query query = querySelector.apply(queryToContents);

        // 2：多路 RRF——把各检索源列表（当前通常为向量 + 关键词）一次性融合
        // 使用 KnowEngineDefaultContent 按 EMBEDDING_ID 判等，双路命中同一片段会合并为一条并累加分、合并来源
        List<Content> fusedContents = fuse(queryToContents);

        if (fusedContents.isEmpty()) {
            return fusedContents;
        }

        // 阶段日志：RRF 融合质量（BadCase 归因：正确块是否被去重吞掉/排名如何）
        logRrfStage(queryToContents, fusedContents);

        // 3：使用 ScoringModel 对候选集重新打分，按分数降序排列，并过滤低于 minScore 的结果，截取 maxResults 条
        // 4：对最终入选片段执行父分段扩窗（短父块取全文 / 长父块取命中位置邻域窗口），并施加全局字符预算
        return expandParents(reRankAndFilter(fusedContents, query));
    }

    /**
     * 多路 RRF：将入参中每一路检索器返回的有序列表，交给 {@link KnowEngineReciprocalRankFuser} 一次融合
     * 当前流水线只有 1 个 Query、2 路检索器，因此入参展平后通常是 {@code [向量列表, 关键词列表]}
     * 不使用 LangChain4j 默认 {@code ReciprocalRankFuser}：其对 {@code DefaultContent} 的判等会因
     * {@code RETRIEVAL_SOURCE} 不同而把同一片段当成两条，无法正确累加 RRF 分与合并来源
     */
    protected List<Content> fuse(Map<Query, Collection<List<Content>>> queryToContents) {
        List<List<KnowEngineDefaultContent>> listsOfContents = queryToContents.values().stream()
                .flatMap(Collection::stream)
                .map(list -> list.stream()
                        .map(content -> new KnowEngineDefaultContent((DefaultContent) content))
                        .toList())
                .toList();

        if (listsOfContents.isEmpty()) {
            return emptyList();
        }

        return KnowEngineReciprocalRankFuser.fuse(listsOfContents);
    }

    /**
     * 用 ScoringModel 对融合后的候选重新打分，再过滤、截断
     * 注意点：
     *   BGE 吃的是 {@link TextSegment} 文本，不是 Content 对象，所以先抽出 segment 批量 {@code scoreAll}
     *   {@code putIfAbsent}：同一 TextSegment 若出现多次，保留第一次对应的原始 Content（及其元数据）
     *   写出时把 BGE 分数写入 {@code RERANKED_SCORE}，并拷贝原 Content 元数据，供前端引用展示
     *   若 minScore 过滤后为空，按 RRF 顺序回退取前 {@link #EMPTY_FILTER_FALLBACK_LIMIT} 条，并写回 BGE 分
     *
     * @param contents 多路 RRF 之后的候选（已按 RRF 分降序）
     * @param query    阶段一选出的、给 BGE 当「问题」用的 Query
     */
    protected List<Content> reRankAndFilter(List<Content> contents, Query query) {
        long startMs = System.currentTimeMillis();

        // TextSegment → 原始 Content，便于打分后把元数据带回去
        Map<TextSegment, Content> segmentToOriginal = new HashMap<>();
        for (Content content : contents) {
            segmentToOriginal.putIfAbsent(content.textSegment(), content);
        }

        List<TextSegment> segments = contents.stream().map(Content::textSegment).collect(Collectors.toList());

        // 一次批量打分，避免对每个片段单独调模型
        List<Double> scores = scoringModel.scoreAll(segments, query.text()).content();

        Map<TextSegment, Double> segmentToScore = new HashMap<>();
        for (int i = 0; i < segments.size(); i++) {
            segmentToScore.put(segments.get(i), scores.get(i));
        }

        // 低于 minScore 的丢掉 → 按 BGE 分从高到低 → 写回分数元数据 → 截取 maxResults
        List<Content> filtered = segmentToScore.entrySet().stream()
                .filter(entry -> minScore == null || entry.getValue() >= minScore)
                .sorted(Map.Entry.<TextSegment, Double>comparingByValue().reversed())
                .map(entry -> {
                    Content original = segmentToOriginal.get(entry.getKey());
                    return Content.from(entry.getKey(),
                            RetrievalSourceUtil.copyMetadataWithRerankScore(original, entry.getValue()));
                })
                .limit(maxResults)
                .collect(Collectors.toList());

        boolean fallbackApplied = false;
        List<Content> result = filtered;
        if (filtered.isEmpty()) {
            // 保护分支：过滤后为空时，按 RRF 顺序取前 N 条，写回已有 BGE 分（不再按 minScore 丢弃）
            log.warn("Rerank minScore filter emptied results (minScore={}, candidates={}), fallback to RRF top {}",
                    minScore, contents.size(), EMPTY_FILTER_FALLBACK_LIMIT);
            result = contents.stream()
                    .limit(EMPTY_FILTER_FALLBACK_LIMIT)
                    .map(content -> {
                        TextSegment segment = content.textSegment();
                        Double score = segmentToScore.get(segment);
                        return Content.from(segment, RetrievalSourceUtil.copyMetadataWithRerankScore(content, score));
                    })
                    .collect(Collectors.toList());
            fallbackApplied = true;
        }

        logRerankStage(contents, segments, scores, result, fallbackApplied, startMs);
        return result;
    }

    /**
     * 阶段日志：BGE 打分明细（每个候选的 chunkId / 原始 logit / 文本长度）与过滤结果，
     * 供 BadCase 归因（阈值误杀、长文本截断、候选被吞、保护分支是否触发）
     */
    private void logRerankStage(List<Content> contents, List<TextSegment> segments, List<Double> scores,
                                List<Content> kept, boolean fallbackApplied, long startMs) {
        if (!StageLogger.isEnabled()) {
            return;
        }
        List<Map<String, Object>> scored = new ArrayList<>();
        for (int i = 0; i < segments.size(); i++) {
            TextSegment segment = segments.get(i);
            Map<String, Object> item = new LinkedHashMap<>();
            item.put("chunkId", chunkIdOf(segment));
            item.put("logit", scores.get(i));
            item.put("chars", segment.text().length());
            scored.add(item);
        }
        StageLogger.stage("rerank")
                .kv("model", scoringModel.getClass().getSimpleName())
                .kv("threshold", minScore)
                .kv("candidates", contents.size())
                .kv("scored", scored)
                .kv("kept", kept.stream().map(content -> chunkIdOf(content.textSegment())).toList())
                .kv("fallbackApplied", fallbackApplied)
                .kv("latencyMs", System.currentTimeMillis() - startMs)
                .log();
    }

    private String chunkIdOf(Content content) {
        String chunkId = chunkIdOf(content.textSegment());
        if (chunkId != null) {
            return chunkId;
        }
        Object embeddingId = content.metadata().get(ContentMetadata.EMBEDDING_ID);
        return embeddingId == null ? null : embeddingId.toString();
    }

    private String chunkIdOf(TextSegment segment) {
        return segment.metadata().getString(CHUNK_ID);
    }

    /**
     * 父分段扩窗：在重排选出最终 Top-K 之后执行，只改文本，不改 chunkId / chunk 身份元数据
     *   parentChunkId 为空：保持原文本
     *   父块不超过 {@link #SHORT_PARENT_MAX_CHARS}：返回父块全文
     *   父块过长：返回命中子块在父块中的邻域窗口（前后各 {@link #WINDOW_SIDE_CHARS} 字符，就近句读边界收口）
     *   单项不超过 {@link #PER_ITEM_MAX_CHARS}；所有条目累计不超过 {@link #TOTAL_BUDGET_CHARS}，
     *   超预算时退回该条目的子块原文或按剩余预算截断
     */
    protected List<Content> expandParents(List<Content> contents) {
        if (segmentService == null || contents == null || contents.isEmpty()) {
            return contents;
        }
        long startMs = System.currentTimeMillis();
        List<Content> expanded = new ArrayList<>(contents.size());
        List<Map<String, Object>> stageItems = StageLogger.isEnabled() ? new ArrayList<>() : null;
        int remaining = TOTAL_BUDGET_CHARS;
        for (Content content : contents) {
            String childText = content.textSegment().text();
            String text = childText;
            String mode = "child";
            String parentChunkId = content.textSegment().metadata().getString(PARENT_CHUNK_ID);
            if (parentChunkId != null) {
                String parentText = segmentService.getTextByChunkId(parentChunkId);
                if (parentText != null && !parentText.isBlank()) {
                    if (parentText.length() <= SHORT_PARENT_MAX_CHARS) {
                        text = parentText;
                        mode = "parent-full";
                    } else {
                        text = windowAround(parentText, childText);
                        mode = "parent-window";
                    }
                }
            }
            int beforeTrim = text.length();
            if (text.length() > PER_ITEM_MAX_CHARS) {
                text = text.substring(0, PER_ITEM_MAX_CHARS);
            }
            if (text.length() > remaining) {
                text = childText.length() <= remaining ? childText : text.substring(0, Math.max(remaining, 0));
            }
            remaining -= text.length();
            if (stageItems != null) {
                Map<String, Object> item = new LinkedHashMap<>();
                item.put("chunkId", chunkIdOf(content));
                item.put("parentChunkId", parentChunkId);
                item.put("mode", mode);
                item.put("chars", text.length());
                item.put("trimmed", text.length() < beforeTrim);
                stageItems.add(item);
            }
            TextSegment segment = TextSegment.from(text, content.textSegment().metadata());
            expanded.add(Content.from(segment, content.metadata()));
        }
        if (stageItems != null) {
            StageLogger.stage("expand")
                    .kv("items", stageItems)
                    .kv("usedChars", TOTAL_BUDGET_CHARS - remaining)
                    .kv("budgetChars", TOTAL_BUDGET_CHARS)
                    .kv("latencyMs", System.currentTimeMillis() - startMs)
                    .log();
        }
        return expanded;
    }

    /**
     * 在父块全文中定位命中子块，取其前后邻域；定位失败或窗口无效时退回子块原文
     */
    private String windowAround(String parentText, String childText) {
        int idx = parentText.indexOf(childText);
        if (idx < 0) {
            return childText;
        }
        int start = Math.max(0, idx - WINDOW_SIDE_CHARS);
        int end = Math.min(parentText.length(), idx + childText.length() + WINDOW_SIDE_CHARS);
        start = snapToBoundary(parentText, start);
        end = snapToBoundary(parentText, end);
        if (end <= start) {
            return childText;
        }
        return parentText.substring(start, end);
    }

    /**
     * 从给定位置向后寻找最近的句读/换行边界，避免窗口从句子中间开始或结束
     */
    private int snapToBoundary(String text, int pos) {
        for (int i = pos; i < Math.min(text.length(), pos + 100); i++) {
            char c = text.charAt(i);
            if (c == '。' || c == '！' || c == '？' || c == '\n') {
                return i + 1;
            }
        }
        return pos;
    }

    /**
     * 阶段日志：RRF 融合质量（每路规模与命中 id、融后总量与 Top 排名/来源），
     * 供 BadCase 归因（正确块是否被兄弟去重吞掉、双路来源是否合并为 HYBRID）
     */
    private void logRrfStage(Map<Query, Collection<List<Content>>> queryToContents, List<Content> fusedContents) {
        if (!StageLogger.isEnabled()) {
            return;
        }
        List<Map<String, Object>> routes = new ArrayList<>();
        for (List<Content> list : queryToContents.values().stream().flatMap(Collection::stream).toList()) {
            Map<String, Object> route = new LinkedHashMap<>();
            route.put("size", list.size());
            route.put("ids", list.stream().map(this::chunkIdOf).toList());
            routes.add(route);
        }
        List<Map<String, Object>> top = new ArrayList<>();
        int limit = Math.min(fusedContents.size(), 10);
        for (int i = 0; i < limit; i++) {
            Content content = fusedContents.get(i);
            Map<String, Object> item = new LinkedHashMap<>();
            item.put("chunkId", chunkIdOf(content));
            item.put("rrfRank", i + 1);
            item.put("source", content.textSegment().metadata().getString(RETRIEVAL_SOURCE));
            top.add(item);
        }
        StageLogger.stage("rrf")
                .kv("routes", routes)
                .kv("fusedCount", fusedContents.size())
                .kv("top", top)
                .log();
    }

    /**
     * 建造器；ChatService 典型配置：scoringModel=BGE，minScore=0.6，maxResults=5，
     * querySelector 取 Map 中第一个 Query
     */
    public static class ReRankingContentAggregatorBuilder {
        private ScoringModel scoringModel;
        private Function<Map<Query, Collection<List<Content>>>, Query> querySelector;
        private Double minScore;
        private Integer maxResults;
        private SegmentService segmentService;

        ReRankingContentAggregatorBuilder() {
        }

        /** 重排打分模型，必填 */
        public ReRankingContentAggregatorBuilder scoringModel(ScoringModel scoringModel) {
            this.scoringModel = scoringModel;
            return this;
        }

        /** 选出 BGE 打分用的 Query，必填 */
        public ReRankingContentAggregatorBuilder querySelector(Function<Map<Query, Collection<List<Content>>>, Query> querySelector) {
            this.querySelector = querySelector;
            return this;
        }

        /** BGE 分数下限，低于则丢弃；null 表示不过滤 */
        public ReRankingContentAggregatorBuilder minScore(Double minScore) {
            this.minScore = minScore;
            return this;
        }

        /** 最终最多返回几条；不设则不截断 */
        public ReRankingContentAggregatorBuilder maxResults(Integer maxResults) {
            this.maxResults = maxResults;
            return this;
        }

        /** 分段服务：供重排后的父分段扩窗读取父块全文 */
        public ReRankingContentAggregatorBuilder segmentService(SegmentService segmentService) {
            this.segmentService = segmentService;
            return this;
        }

        public KnowEngineReRankingContentAggregator build() {
            return new KnowEngineReRankingContentAggregator(this.scoringModel, this.querySelector, this.minScore, this.maxResults, this.segmentService);
        }
    }
}