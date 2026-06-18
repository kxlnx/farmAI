package know.engine.rag.controller;

import know.engine.common.Result;
import know.engine.rag.service.RagSearchService;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

import java.util.Map;

/**
 * RAG 检索 API。
 * <p>
 * 与聊天链路同一套检索管线：双路召回（向量 KNN + 全文 BM25）→ RRF 融合 → BGE 重排 → 父块扩窗。
 * 可选 {@code rewrite=true} 启用 LLM 查询改写（适合多轮指代消解场景）。
 * <p>
 * 请求：{@code {"query": "问题", "topK": 5, "rewrite": false}}
 * 响应：{@code data.results[]} 含 score/rerankScore/source/embeddingId/chunkId/docId/fileName/version/text
 */
@RestController
@RequestMapping("/api/rag")
public class RagSearchController {

    private static final int DEFAULT_TOP_K = 5;

    @Autowired
    private RagSearchService ragSearchService;

    /**
     * 语义检索：增强管线（RRF 融合 + BGE 重排 + 父块扩窗）返回 Top-K 命中片段
     */
    @PostMapping("/search")
    public Result<Map<String, Object>> search(@RequestBody Map<String, Object> body) {
        String query = body.get("query") == null ? "" : String.valueOf(body.get("query")).trim();
        if (query.isEmpty()) {
            return Result.fail("query 不能为空");
        }

        int topK = DEFAULT_TOP_K;
        Object topKObj = body.get("topK");
        if (topKObj instanceof Number number && number.intValue() > 0) {
            topK = number.intValue();
        }

        boolean rewrite = false;
        Object rewriteObj = body.get("rewrite");
        if (rewriteObj != null) {
            rewrite = Boolean.parseBoolean(String.valueOf(rewriteObj));
        }

        return Result.ok(ragSearchService.search(query, topK, rewrite));
    }
}
