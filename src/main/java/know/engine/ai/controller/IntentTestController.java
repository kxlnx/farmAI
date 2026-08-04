package know.engine.ai.controller;

import know.engine.ai.entity.IntentRecognitionResult;
import know.engine.ai.service.IntentRecognitionService;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

import java.util.Map;
import java.util.UUID;

/**
 * 意图识别测试接口（仅用于评测/调试，不参与业务链路）
 */
@RestController
@RequestMapping("/api/intent")
public class IntentTestController {

    @Autowired
    private IntentRecognitionService intentRecognitionService;

    /**
     * 单条意图识别：默认每条请求使用独立 conversationId，保证无历史干扰
     */
    @PostMapping("/test")
    public IntentRecognitionResult test(@RequestBody Map<String, String> body) {
        String question = body.get("question");
        String conversationId = body.getOrDefault("conversationId", "intent-test-" + UUID.randomUUID());
        return intentRecognitionService.chat(conversationId, question);
    }
}
