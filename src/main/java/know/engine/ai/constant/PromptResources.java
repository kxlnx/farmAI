package know.engine.ai.constant;

import know.engine.ai.prompt.PromptService;

/**
 * 提示词资源路径常量，对应 {@code src/main/resources/prompts/} 下的文本文件
 * 由 {@link PromptService} 加载，或在 {@code @SystemMessage(fromResource=...)} 中直接引用
 */
public final class PromptResources {

    private static final String PROMPT_ROOT = "prompts/";

    /** 意图识别系统提示词，用于判断用户问题是知识问答还是闲聊 */
    public static final String INTENT_RECOGNITION = PROMPT_ROOT + "intent-recognition-new-prompt.txt";

    /** 通用问答系统提示词，无 RAG 上下文时的默认回答模板 */
    public static final String GENERIC_QA = PROMPT_ROOT + "generic-qa-prompt.txt";

    /** 查询改写提示词，将用户原始问题改写为更适合检索的表述 */
    public static final String QUERY_REWRITE = PROMPT_ROOT + "query-rewrite-prompt.txt";

    /** 图片描述用户提示词，用于文档解析时对图片内容生成文字描述 */
    public static final String IMAGE_DESCRIPTION_USER = PROMPT_ROOT + "image-description-user-prompt.txt";

    /**
     * Anthropic Contextual Retrieval：为每个 chunk 生成 50~100 token 的上下位前缀，
     * 拼在 chunk 正文前，embedding 和 BM25 都索引带前缀文本。
     */
    public static final String CONTEXTUAL_RETRIEVAL = PROMPT_ROOT + "contextual-retrieval-prompt.txt";

    /** 会话标题生成系统提示词 */
    public static final String TITLE_SUMMARY_SYSTEM = PROMPT_ROOT + "title-summary-system-prompt.txt";

    /** 会话标题生成用户提示词，携带用户首条问题作为输入 */
    public static final String TITLE_SUMMARY_USER = PROMPT_ROOT + "title-summary-user-prompt.txt";

    /** 通用闲聊系统提示词，用于 {@link know.engine.ai.service.CommonChatService} */
    public static final String COMMON_CHAT_SYSTEM = PROMPT_ROOT + "common-chat-system-prompt.txt";

    /** RAG 内容注入提示词，将检索到的知识片段拼入 LLM 上下文 */
    public static final String RAG_CONTENT_INJECTOR = PROMPT_ROOT + "rag-content-injector-prompt.txt";

    /** RAG 评测：回答忠实度（Faithfulness） */
    public static final String EVAL_FAITHFULNESS = PROMPT_ROOT + "eval-faithfulness-prompt.txt";

    /** RAG 评测：回答相关性（Answer Relevancy） */
    public static final String EVAL_RELEVANCY = PROMPT_ROOT + "eval-relevancy-prompt.txt";

    /** RAG 评测：回答正确性（Answer Correctness） */
    public static final String EVAL_CORRECTNESS = PROMPT_ROOT + "eval-correctness-prompt.txt";

    /** RAG 评测：上下文精确率（Context Precision） */
    public static final String EVAL_CONTEXT_PRECISION = PROMPT_ROOT + "eval-context-precision-prompt.txt";

    /** RAG 评测：上下文召回率（Context Recall） */
    public static final String EVAL_CONTEXT_RECALL = PROMPT_ROOT + "eval-context-recall-prompt.txt";

    /** RAG 评测：RAGAS 口径上下文精确率（逐片段判相关 + precision@k） */
    public static final String EVAL_CONTEXT_PRECISION_RAGAS = PROMPT_ROOT + "eval-context-precision-ragas-prompt.txt";

    /** RAGAS Faithfulness：把答案拆成陈述 */
    public static final String EVAL_FAITHFULNESS_STATEMENTS = PROMPT_ROOT + "eval-faithfulness-statements-prompt.txt";

    /** RAGAS Faithfulness：逐条判陈述是否被上下文支持 */
    public static final String EVAL_FAITHFULNESS_VERDICT = PROMPT_ROOT + "eval-faithfulness-verdict-prompt.txt";

    /** RAGAS Response Relevancy：由答案反推问题 */
    public static final String EVAL_RELEVANCY_QUESTIONS = PROMPT_ROOT + "eval-relevancy-questions-prompt.txt";

    /** RAGAS Answer Correctness：陈述级 TP/FP/FN */
    public static final String EVAL_ANSWER_CORRECTNESS = PROMPT_ROOT + "eval-answer-correctness-prompt.txt";

    /** RAG 评测：RAGAS 口径上下文召回率（单 prompt：拆参考答案论断 + 逐条归因） */
    public static final String EVAL_CONTEXT_RECALL_RAGAS = PROMPT_ROOT + "eval-context-recall-ragas-prompt.txt";

    private PromptResources() {
    }
}
