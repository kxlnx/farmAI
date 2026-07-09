package know.engine.chat.controller;

import know.engine.ai.entity.IntentRecognitionResult;
import know.engine.ai.service.IntentRecognitionService;
import know.engine.common.Result;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.UUID;

/**
 * 意图识别 API。
 * <p>
 * 复用聊天链路的 {@link IntentRecognitionService}（LangChain4j @AiService + qwen + 会话记忆），
 * 判断用户问题属于「知识问答」还是「闲聊/通用问答」，并返回结构化推理过程。
 * <p>
 * 请求：{@code {"query": "问题", "conversationId": "可选"}}
 * 响应：{@code data.related}（是否需要检索知识库）/ {@code data.intent}（分类）/ {@code data.reasoning}（推理过程）
 * <p>
 * 未传 {@code conversationId} 时使用一次性探针会话 ID，避免污染真实会话记忆（Redis 键 1 小时自动过期）。
 */
@RestController
@RequestMapping("/api/chat")
public class ChatIntentController {

    private static final String PROBE_PREFIX = "intent-probe-";

    @Autowired
    private IntentRecognitionService intentRecognitionService;

    @PostMapping("/intent")
    public Result<Map<String, Object>> recognize(@RequestBody Map<String, Object> body) {
        String query = body.get("query") == null ? "" : String.valueOf(body.get("query")).trim();
        if (query.isEmpty()) {
            return Result.fail("query 不能为空");
        }
        String conversationId = body.get("conversationId") == null
                ? "" : String.valueOf(body.get("conversationId")).trim();
        String memoryId = conversationId.isEmpty() ? PROBE_PREFIX + UUID.randomUUID() : conversationId;

        try {
            IntentRecognitionResult result = intentRecognitionService.chat(memoryId, query);
            Map<String, Object> data = new LinkedHashMap<>();
            data.put("query", query);
            data.put("related", result.related());
            data.put("intent", result.intent());
            data.put("reasoning", result.reasoning());
            return Result.ok(data);
        } catch (Exception e) {
            return Result.fail("意图识别失败: " + e.getMessage());
        }
    }
}
