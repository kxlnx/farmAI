package know.engine.ai.service;

import com.alibaba.fastjson2.JSON;
import com.alibaba.fastjson2.JSONObject;
import know.engine.ai.entity.IntentRecognitionResult;
import lombok.extern.slf4j.Slf4j;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Component;

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.Optional;

/**
 * Jev-Style 0.8B 意图判定客户端。
 *
 * 调用本地 Python sidecar：POST /decide {"question": "..."}
 * 低置信、超时、异常都返回 empty，由 {@link IntentRouterService} 回退 qwen。
 */
@Slf4j
@Component
public class JevIntentClient {

    @Value("${jev.intent.enabled:false}")
    private boolean enabled;

    @Value("${jev.intent.url:http://127.0.0.1:8010/decide}")
    private String url;

    @Value("${jev.intent.timeout-ms:800}")
    private long timeoutMs;

    @Value("${jev.intent.confidence-threshold:0.6}")
    private double confidenceThreshold;

    private volatile HttpClient httpClient;

    public Optional<IntentRecognitionResult> recognize(String question) {
        if (!enabled || question == null || question.isBlank()) {
            return Optional.empty();
        }
        long started = System.currentTimeMillis();
        try {
            String body = JSON.toJSONString(java.util.Map.of("question", question));
            HttpRequest request = HttpRequest.newBuilder(URI.create(url))
                    .timeout(Duration.ofMillis(timeoutMs))
                    .header("Content-Type", "application/json")
                    .POST(HttpRequest.BodyPublishers.ofString(body, StandardCharsets.UTF_8))
                    .build();

            HttpResponse<String> response = httpClient().send(request, HttpResponse.BodyHandlers.ofString());
            long cost = System.currentTimeMillis() - started;
            if (response.statusCode() != 200) {
                log.warn("Jev 意图服务返回 {}，回退 qwen，cost={}ms", response.statusCode(), cost);
                return Optional.empty();
            }

            JSONObject json = JSON.parseObject(response.body());
            double confidence = json.getDoubleValue("confidence");
            if (confidence < confidenceThreshold) {
                log.info("Jev 置信度 {}(<{})，回退 qwen，cost={}ms",
                        confidence, confidenceThreshold, cost);
                return Optional.empty();
            }

            String reasoning = json.getString("reasoning");
            String intent = json.getString("intent");
            boolean related = json.getBooleanValue("related");
            log.info("Jev 意图命中: related={}, intent={}, confidence={}, cost={}ms",
                    related, intent, confidence, cost);
            return Optional.of(new IntentRecognitionResult(
                    reasoning == null ? "Jev 本地判决模型" : reasoning,
                    related,
                    intent == null ? (related ? "知识问答" : "闲聊与通用问答") : intent));
        } catch (Exception e) {
            log.warn("Jev 意图调用失败，回退 qwen: {}", e.getMessage());
            return Optional.empty();
        }
    }

    private HttpClient httpClient() {
        if (httpClient == null) {
            synchronized (this) {
                if (httpClient == null) {
                    httpClient = HttpClient.newBuilder()
                            .connectTimeout(Duration.ofMillis(timeoutMs))
                            .build();
                }
            }
        }
        return httpClient;
    }
}
