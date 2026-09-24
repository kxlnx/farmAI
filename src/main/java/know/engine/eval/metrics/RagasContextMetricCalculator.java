package know.engine.eval.metrics;

import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.input.Prompt;
import know.engine.ai.constant.PromptResources;
import know.engine.ai.prompt.PromptService;
import lombok.extern.slf4j.Slf4j;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.beans.factory.annotation.Qualifier;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Component;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/**
 * RAGAS 口径的上下文指标：Context Precision / Context Recall（对齐 RAGAS 原版实现）。
 *
 * <p><b>Context Precision</b>（RAGAS {@code LLMContextPrecisionWithReference}）：
 * 对每个检索片段单独调一次 judge（question + context + reference，输出 verdict 0/1），
 * 再按 {@code Σ_k (precision@k × v_k) / 相关片段数} 计算。
 *
 * <p><b>Context Recall</b>（RAGAS {@code LLMContextRecall}）：
 * 一个 prompt 内完成“拆参考答案论断 + 逐条判断是否可归因到上下文”，
 * 得分为 {@code attributed 论断数 / 论断总数}。
 *
 * <p><b>多次采样</b>：RAGAS 使用 {@code generate_multiple}，默认 n=1；
 * 本项目通过 {@code eval.ragas.samples} 配置采样次数，n&gt;1 时按断言论断/片段索引做多数票（对应 RAGAS ensembler）。
 */
@Slf4j
@Component
public class RagasContextMetricCalculator {

    @Autowired
    @Qualifier("openAiChatModel")
    private ChatModel chatModel;

    @Autowired
    private PromptService promptService;

    @Autowired
    private EvalJudgeResponseParser responseParser;

    /** 采样次数：默认 1，与 RAGAS generate_multiple 默认值一致；>1 时启用多数票 */
    @Value("${eval.ragas.samples:1}")
    private int samples;

    /**
     * Context Precision（RAGAS 原版）：对每个 context 单独判定是否有用于参考答案，
     * 再按 precision@k 加权。
     *
     * @param question  用户问题
     * @param reference 参考答案（RAGAS 的 reference；无参考答案时由调用方传模型回答）
     * @param contexts  检索片段列表（按检索排名）
     */
    public Result contextPrecision(String question, String reference, List<String> contexts) {
        if (contexts == null || contexts.isEmpty()) {
            return new Result(0.0, "无检索上下文");
        }
        List<Boolean> relevance = new ArrayList<>(contexts.size());
        for (String context : contexts) {
            relevance.add(judgeContextRelevance(question, reference, context));
        }
        return new Result(computePrecision(relevance), buildPrecisionReason(relevance));
    }

    /**
     * Context Recall（RAGAS 原版）：单 prompt 完成拆论断 + 逐条归因。
     *
     * @param question  用户问题
     * @param reference 参考答案
     * @param contexts  检索片段列表
     */
    public Result contextRecall(String question, String reference, List<String> contexts) {
        if (contexts == null || contexts.isEmpty()) {
            return new Result(0.0, "无检索上下文");
        }
        List<Boolean> attributed = judgeRecallClassifications(question, reference, String.join("\n", contexts));
        if (attributed.isEmpty()) {
            return new Result(0.0, "未解析到可归因论断");
        }
        int supported = 0;
        for (Boolean item : attributed) {
            if (Boolean.TRUE.equals(item)) {
                supported++;
            }
        }
        return new Result((double) supported / attributed.size(),
                "论断被归因: " + supported + "/" + attributed.size());
    }

    /** 单个片段判“是否有用于参考答案”，采样 n 次后多数票 */
    private boolean judgeContextRelevance(String question, String reference, String context) {
        List<Boolean> votes = new ArrayList<>();
        int sampleCount = Math.max(1, samples);
        for (int i = 0; i < sampleCount; i++) {
            Map<String, Object> variables = Map.of(
                    "question", safe(question),
                    "reference", safe(reference),
                    "context", safe(context));
            Prompt prompt = promptService.getPromptTemplate(PromptResources.EVAL_CONTEXT_PRECISION_RAGAS).apply(variables);
            votes.add(responseParser.parseVerdict(chatModel.chat(prompt.text())));
        }
        return majority(votes);
    }

    /** Context Recall 单 prompt：拆论断 + 归因；采样 n 次后按论断索引多数票 */
    private List<Boolean> judgeRecallClassifications(String question, String reference, String joinedContexts) {
        List<List<Boolean>> sampleResults = new ArrayList<>();
        int sampleCount = Math.max(1, samples);
        for (int i = 0; i < sampleCount; i++) {
            Map<String, Object> variables = Map.of(
                    "question", safe(question),
                    "context", joinedContexts,
                    "answer", safe(reference));
            Prompt prompt = promptService.getPromptTemplate(PromptResources.EVAL_CONTEXT_RECALL_RAGAS).apply(variables);
            sampleResults.add(responseParser.parseAttributions(chatModel.chat(prompt.text())));
        }
        return ensembleByIndex(sampleResults);
    }

    /**
     * RAGAS Context Precision 公式：
     * relevance 为逐片段 0/1；对每个相关位置 k 计算 precision@k，
     * 求和后除以相关片段总数；没有相关片段时为 0（RAGAS 分母 +1e-10 等价）。
     */
    static double computePrecision(List<Boolean> relevance) {
        if (relevance == null || relevance.isEmpty()) {
            return 0.0;
        }
        int totalRelevant = 0;
        for (Boolean rel : relevance) {
            if (Boolean.TRUE.equals(rel)) {
                totalRelevant++;
            }
        }
        if (totalRelevant == 0) {
            return 0.0;
        }
        double sum = 0.0;
        int hits = 0;
        for (int i = 0; i < relevance.size(); i++) {
            if (Boolean.TRUE.equals(relevance.get(i))) {
                hits++;
                sum += (double) hits / (i + 1);
            }
        }
        return sum / totalRelevant;
    }

    /** 同一片段的多次 verdict 多数票 */
    private boolean majority(List<Boolean> votes) {
        int yes = 0;
        for (Boolean vote : votes) {
            if (Boolean.TRUE.equals(vote)) {
                yes++;
            }
        }
        return yes * 2 > votes.size();
    }

    /** 多条采样结果按索引多数票（对应 RAGAS ensembler） */
    private List<Boolean> ensembleByIndex(List<List<Boolean>> samples) {
        int maxSize = 0;
        for (List<Boolean> sample : samples) {
            maxSize = Math.max(maxSize, sample.size());
        }
        List<Boolean> merged = new ArrayList<>(maxSize);
        for (int i = 0; i < maxSize; i++) {
            List<Boolean> votes = new ArrayList<>();
            for (List<Boolean> sample : samples) {
                if (i < sample.size()) {
                    votes.add(sample.get(i));
                }
            }
            merged.add(majority(votes));
        }
        return merged;
    }

    private String buildPrecisionReason(List<Boolean> relevance) {
        StringBuilder builder = new StringBuilder("逐片段 verdict: ");
        for (int i = 0; i < relevance.size(); i++) {
            if (i > 0) {
                builder.append(", ");
            }
            builder.append('#').append(i + 1).append('=')
                    .append(Boolean.TRUE.equals(relevance.get(i)) ? 1 : 0);
        }
        return builder.toString();
    }

    private String safe(String text) {
        return text == null ? "" : text;
    }

    /** 指标结果：分数 + 可归因理由 */
    public record Result(double score, String reason) {
    }
}
