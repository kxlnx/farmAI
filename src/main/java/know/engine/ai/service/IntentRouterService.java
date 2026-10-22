package know.engine.ai.service;

import know.engine.ai.entity.IntentRecognitionResult;
import lombok.extern.slf4j.Slf4j;
import org.springframework.stereotype.Service;

import java.util.Optional;

/**
 * 意图识别路由器：
 * 1. 优先调用本地 Jev-Style 0.8B（快、零 token 成本）；
 * 2. 低置信、超时、异常时回退 qwen 的 {@link IntentRecognitionService}；
 * 3. 保证 ChatService 只依赖一个入口，不关心底层模型。
 */
@Slf4j
@Service
public class IntentRouterService {

    private final JevIntentClient jevIntentClient;
    private final IntentRecognitionService intentRecognitionService;

    public IntentRouterService(JevIntentClient jevIntentClient,
                               IntentRecognitionService intentRecognitionService) {
        this.jevIntentClient = jevIntentClient;
        this.intentRecognitionService = intentRecognitionService;
    }

    public IntentRecognitionResult recognize(String conversationId, String question) {
        Optional<IntentRecognitionResult> jevResult = jevIntentClient.recognize(question);
        if (jevResult.isPresent()) {
            return jevResult.get();
        }
        return intentRecognitionService.chat(conversationId, question);
    }
}
