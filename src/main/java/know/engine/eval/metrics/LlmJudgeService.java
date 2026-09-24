package know.engine.eval.metrics;

import know.engine.ai.constant.PromptResources;
import know.engine.ai.prompt.PromptService;
import know.engine.chat.entity.ChatMessage;
import know.engine.eval.model.EvalCase;
import know.engine.eval.model.EvalCaseResult;
import know.engine.eval.model.GenerationScores;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.openai.OpenAiEmbeddingModel;
import dev.langchain4j.model.input.Prompt;
import lombok.extern.slf4j.Slf4j;
import org.apache.commons.collections4.CollectionUtils;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.beans.factory.annotation.Qualifier;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;

import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;

/**
 * LLM-as-Judge：生成质量 + 检索上下文质量（Context Precision / Recall）
 */
@Service
@Slf4j
public class LlmJudgeService {

    // 注入聊天模型，指定 OpenAI 聊天模型 Bean，用于发起 Judge 调用的模型
    @Autowired
    @Qualifier("openAiChatModel")
    private ChatModel chatModel;

    /** 与 RAGAS Response Relevancy / Answer Correctness 的 embedding 相似度使用 */
    @Autowired
    private OpenAiEmbeddingModel openAiEmbeddingModel;

    /** RAGAS Response Relevancy 默认生成 3 个问题 */
    @Value("${eval.ragas.relevancy-questions:3}")
    private int relevancyQuestions;

    // 注入 Prompt 服务，负责加载与填充 Prompt 模板
    @Autowired
    private PromptService promptService;

    // 注入响应解析器，解析 Judge 返回的 JSON
    @Autowired
    private EvalJudgeResponseParser responseParser;

    // RAGAS 口径上下文指标计算器（逐片段相关性 / 逐论断支撑）
    @Autowired
    private RagasContextMetricCalculator ragasContextMetricCalculator;

    // 对单条用例执行全量 Judge
    public GenerationScores judge(EvalCase evalCase, EvalCaseResult caseResult) {
        // 初始化评分容器
        GenerationScores scores = new GenerationScores();
        // 推理失败则无法评分
        if (!caseResult.isSuccess()) {
            // 返回空评分
            return scores;
        }

        // 取出问题
        String question = evalCase.getQuestion();
        // 取出模型回答
        String answer = caseResult.getAnswer();
        // 格式化检索上下文
        String contexts = formatContexts(caseResult.getRagReferences());

        // 检索片段列表（RAGAS CP 逐片段调用 / CR 合并为一个 context）
        List<String> contextTexts = extractContextTexts(caseResult);
        // 先评上下文 Precision/Recall
        judgeContextMetrics(evalCase, scores, question, contexts, answer, contextTexts);

        // 回答为空则跳过回答类指标
        if (answer == null || answer.isBlank()) {
            // 记录告警
            log.warn("跳过回答类 Judge，回答为空: caseId={}", evalCase.getId());
            // 仅返回已有上下文评分
            return scores;
        }

        // 忠实度评分可能因模型输出异常失败
        try {
            // 评忠实度
            EvalJudgeResponseParser.JudgeScore faithfulness = judgeFaithfulness(question, contexts, answer);
            // 写入忠实度分数
            scores.setFaithfulness(faithfulness.getScore());
            // 写入忠实度理由
            scores.setFaithfulnessReason(faithfulness.getReason());
        } catch (Exception e) {
            // 捕获单指标失败，避免中断整条评测
            log.warn("Faithfulness 评分失败: caseId={}, error={}", evalCase.getId(), e.getMessage());
        }

        // 相关性评分独立容错
        try {
            // 评相关性
            EvalJudgeResponseParser.JudgeScore relevancy = judgeRelevancy(question, answer);
            // 写入相关性分数
            scores.setRelevancy(relevancy.getScore());
            // 写入相关性理由
            scores.setRelevancyReason(relevancy.getReason());
        } catch (Exception e) {
            log.warn("Relevancy 评分失败: caseId={}, error={}", evalCase.getId(), e.getMessage());
        }

        // 有标准答案才评正确性
        if (evalCase.hasAnswerGroundTruth()) {
            // 正确性评分独立容错
            try {
                // 评答案正确性：传入问题、标准答案、模型答案
                EvalJudgeResponseParser.JudgeScore correctness = judgeAnswerCorrectness(
                        question, evalCase.getGroundTruthAnswer(), answer);
                // 写入正确性分数
                scores.setAnswerCorrectness(correctness.getScore());
                // 写入正确性理由
                scores.setAnswerCorrectnessReason(correctness.getReason());
            } catch (Exception e) {
                log.warn("Answer Correctness 评分失败: caseId={}, error={}", evalCase.getId(), e.getMessage());
            }
        }

        // 返回聚合后的生成评分
        return scores;
    }

    // 评上下文质量（Precision / Recall）
    private void judgeContextMetrics(EvalCase evalCase, GenerationScores scores, String question, String contexts,
                                     String answer, List<String> contextTexts) {
        // 有检索片段才评精确率
        if (!contextTexts.isEmpty()) {
            // RAGAS 口径：优先用参考答案判断片段是否有用；无参考答案时用模型回答
            String reference = evalCase.hasAnswerGroundTruth() ? evalCase.getGroundTruthAnswer() : answer;
            if (reference != null && !reference.isBlank()) {
                // 精确率评分容错
                try {
                    // 评 Context Precision（逐片段调 judge）
                    EvalJudgeResponseParser.JudgeScore precision = judgeContextPrecision(question, reference, contextTexts);
                    // 写入精确率分数
                    scores.setContextPrecision(precision.getScore());
                    // 写入精确率理由
                    scores.setContextPrecisionReason(precision.getReason());
                } catch (Exception e) {
                    log.warn("Context Precision 评分失败: caseId={}, error={}", evalCase.getId(), e.getMessage());
                }
            }
        }

        // 有标准答案且有检索片段才评召回
        if (evalCase.hasAnswerGroundTruth() && !contextTexts.isEmpty()) {
            // 召回率评分容错
            try {
                // 评 Context Recall（单 prompt：拆论断 + 归因）
                EvalJudgeResponseParser.JudgeScore recall = judgeContextRecall(
                        question, evalCase.getGroundTruthAnswer(), contextTexts);
                // 写入召回率分数
                scores.setContextRecall(recall.getScore());
                // 写入召回率理由
                scores.setContextRecallReason(recall.getReason());
            } catch (Exception e) {
                log.warn("Context Recall 评分失败: caseId={}, error={}", evalCase.getId(), e.getMessage());
            }
        }
    }

    /** 从用例推理结果中取出检索片段文本（按引用顺序，即检索排名） */
    private List<String> extractContextTexts(EvalCaseResult caseResult) {
        List<ChatMessage.RagReference> references = caseResult.getRagReferences();
        if (references == null || references.isEmpty()) {
            return List.of();
        }
        return references.stream()
                .map(ChatMessage.RagReference::getChunkContent)
                .filter(text -> text != null && !text.isBlank())
                .toList();
    }

    // 忠实度 Judge
    private EvalJudgeResponseParser.JudgeScore judgeFaithfulness(String question, String contexts, String answer) {
        Map<String, Object> statementVars = new HashMap<>();
        statementVars.put("answer", answer);
        Prompt statementPrompt = promptService.getPromptTemplate(PromptResources.EVAL_FAITHFULNESS_STATEMENTS)
                .apply(statementVars);
        List<String> statements = responseParser.parseStringList(chatModel.chat(statementPrompt.text()), "statements");
        if (statements.isEmpty()) {
            return new EvalJudgeResponseParser.JudgeScore(0.0, "RAGAS Faithfulness: 未拆出陈述");
        }

        int supported = 0;
        StringBuilder verdicts = new StringBuilder();
        for (String statement : statements) {
            Map<String, Object> verdictVars = new HashMap<>();
            verdictVars.put("statement", statement);
            verdictVars.put("contexts", contexts);
            Prompt verdictPrompt = promptService.getPromptTemplate(PromptResources.EVAL_FAITHFULNESS_VERDICT)
                    .apply(verdictVars);
            boolean ok = responseParser.parseVerdict(chatModel.chat(verdictPrompt.text()));
            if (ok) {
                supported++;
            }
            verdicts.append(ok ? "1" : "0");
        }
        double score = (double) supported / statements.size();
        return new EvalJudgeResponseParser.JudgeScore(score,
                "RAGAS Faithfulness: supported=" + supported + "/" + statements.size()
                        + ", verdicts=" + verdicts);
    }

    // 相关性 Judge
    private EvalJudgeResponseParser.JudgeScore judgeRelevancy(String question, String answer) {
        Map<String, Object> vars = new HashMap<>();
        vars.put("answer", answer);
        vars.put("num_questions", relevancyQuestions);
        Prompt prompt = promptService.getPromptTemplate(PromptResources.EVAL_RELEVANCY_QUESTIONS).apply(vars);
        List<String> questions = responseParser.parseStringList(chatModel.chat(prompt.text()), "questions");
        if (questions.isEmpty()) {
            return new EvalJudgeResponseParser.JudgeScore(0.0, "RAGAS Response Relevancy: 未生成问题");
        }

        float[] questionVector = embedVector(question);
        double sum = 0.0;
        for (String generated : questions) {
            sum += cosineSimilarity(questionVector, embedVector(generated));
        }
        double score = clamp01(sum / questions.size());
        return new EvalJudgeResponseParser.JudgeScore(score,
                "RAGAS Response Relevancy: generated=" + questions.size()
                        + ", avg cosine=" + String.format("%.4f", score));
    }

    // 正确性 Judge
    private EvalJudgeResponseParser.JudgeScore judgeAnswerCorrectness(String question, String groundTruthAnswer,
                                                                       String answer) {
        Map<String, Object> vars = new HashMap<>();
        vars.put("answer", answer);
        vars.put("ground_truth_answer", groundTruthAnswer);
        Prompt prompt = promptService.getPromptTemplate(PromptResources.EVAL_ANSWER_CORRECTNESS).apply(vars);
        String raw = chatModel.chat(prompt.text());

        int tp = responseParser.parseStringList(raw, "tp").size();
        int fp = responseParser.parseStringList(raw, "fp").size();
        int fn = responseParser.parseStringList(raw, "fn").size();

        double factual = tp == 0 ? 0.0 : (double) tp / (tp + 0.5 * (fp + fn));
        double semantic = clamp01(cosineSimilarity(embedVector(answer), embedVector(groundTruthAnswer)));
        double score = 0.75 * factual + 0.25 * semantic;
        return new EvalJudgeResponseParser.JudgeScore(score,
                "RAGAS Answer Correctness: TP=" + tp + ", FP=" + fp + ", FN=" + fn
                        + ", factual=" + String.format("%.4f", factual)
                        + ", semantic=" + String.format("%.4f", semantic));
    }

    // 上下文精确率 Judge（RAGAS 原版：每个片段单独判定是否有用于参考答案，再算 precision@k）
    private EvalJudgeResponseParser.JudgeScore judgeContextPrecision(String question, String reference, List<String> contexts) {
        // 委托 RAGAS 口径计算器
        RagasContextMetricCalculator.Result result =
                ragasContextMetricCalculator.contextPrecision(question, reference, contexts);
        // 包装为统一评分结构
        return new EvalJudgeResponseParser.JudgeScore(result.score(), result.reason());
    }

    // 上下文召回率 Judge（RAGAS 原版：单 prompt 拆论断 + 归因）
    private EvalJudgeResponseParser.JudgeScore judgeContextRecall(String question, String groundTruthAnswer, List<String> contexts) {
        // 委托 RAGAS 口径计算器
        RagasContextMetricCalculator.Result result =
                ragasContextMetricCalculator.contextRecall(question, groundTruthAnswer, contexts);
        // 包装为统一评分结构
        return new EvalJudgeResponseParser.JudgeScore(result.score(), result.reason());
    }

    /** 文本 embedding，用于 RAGAS 的相似度计算 */
    private float[] embedVector(String text) {
        return openAiEmbeddingModel.embed(text == null ? "" : text).content().vector();
    }

    /** 余弦相似度 */
    private double cosineSimilarity(float[] a, float[] b) {
        if (a == null || b == null || a.length == 0 || b.length == 0 || a.length != b.length) {
            return 0.0;
        }
        double dot = 0.0;
        double normA = 0.0;
        double normB = 0.0;
        for (int i = 0; i < a.length; i++) {
            dot += a[i] * b[i];
            normA += a[i] * a[i];
            normB += b[i] * b[i];
        }
        if (normA == 0.0 || normB == 0.0) {
            return 0.0;
        }
        return dot / (Math.sqrt(normA) * Math.sqrt(normB));
    }

    private double clamp01(double value) {
        return Math.max(0.0, Math.min(1.0, value));
    }

    // 将引用列表格式化为可读上下文
    private String formatContexts(List<ChatMessage.RagReference> references) {
        // 无引用时返回占位文案
        if (CollectionUtils.isEmpty(references)) {
            // 占位，后续逻辑可据此跳过
            return "(无检索上下文)";
        }
        // 对流式处理引用
        return references.stream()
                // 取出分片正文
                .map(ChatMessage.RagReference::getChunkContent)
                // 过滤空内容
                .filter(content -> content != null && !content.isBlank())
                // 收集后再二次处理
                .collect(Collectors.collectingAndThen(
                        // 先收集为列表
                        Collectors.toList(),
                        // 再格式化为带编号文本
                        contents -> {
                            // 过滤后仍为空
                            if (contents.isEmpty()) {
                                // 返回占位
                                return "(无检索上下文)";
                            }
                            // 拼接上下文文本
                            StringBuilder builder = new StringBuilder();
                            // 遍历每个片段
                            for (int i = 0; i < contents.size(); i++) {
                                // 写入片段编号与内容，片段间空行分隔
                                builder.append("[片段").append(i + 1).append("]\n")
                                        .append(contents.get(i))
                                        .append("\n\n");
                            }
                            // 去掉首尾空白后返回
                            return builder.toString().trim();
                        }));
    }
}
