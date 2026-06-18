package know.engine.rag.recheck;

/**
 * 补救检索的请求级上下文。
 *
 * <p>门 2 判 0 条时，聚合器只能拿到检索结果，拿不到"原始问题 / 上一轮问题"，
 * 因此由 {@link know.engine.chat.service.ChatService} 在进入 RAG 管道前写入本线程上下文，
 * 聚合器在补救阶段读取，用完由外层统一清理。</p>
 *
 * <p>只服务单次请求，使用 ThreadLocal 保存，避免污染检索器/聚合器等单例组件。</p>
 */
public final class RagRecheckContext {

    /** 追问短句阈值：不超过该长度视为"短句"，补救时拼接上一轮问题 */
    private static final int SHORT_QUESTION_MAX_CHARS = 12;

    /** 常见指代词/承接词：命中则视为追问，补救时拼接上一轮问题 */
    private static final String[] FOLLOW_UP_HINTS = {
            "这", "那", "它", "其", "该", "此", "继续", "然后", "还有",
            "第", "上面", "刚才", "前面", "上述", "怎么", "为什么", "哪个", "多少"
    };

    private static final ThreadLocal<RagRecheckContext> HOLDER = new ThreadLocal<>();

    private final String currentQuestion;
    private final String previousQuestion;

    private RagRecheckContext(String currentQuestion, String previousQuestion) {
        this.currentQuestion = currentQuestion;
        this.previousQuestion = previousQuestion;
    }

    /**
     * 写入本轮上下文。
     *
     * @param currentQuestion  本轮用户原始问题
     * @param previousQuestion 上一轮用户问题，可为 null
     */
    public static void set(String currentQuestion, String previousQuestion) {
        HOLDER.set(new RagRecheckContext(currentQuestion, previousQuestion));
    }

    public static RagRecheckContext get() {
        return HOLDER.get();
    }

    public static void clear() {
        HOLDER.remove();
    }

    public String currentQuestion() {
        return currentQuestion;
    }

    public String previousQuestion() {
        return previousQuestion;
    }

    /**
     * 补救检索使用的查询文本：
     * 短句或含指代词 → "上一轮问题 + 当前句"（补齐指代）；
     * 其余情况 → 当前原始问题。
     */
    public String recheckQuestion() {
        if (currentQuestion == null || currentQuestion.isBlank()) {
            return previousQuestion;
        }
        boolean followUp = currentQuestion.length() <= SHORT_QUESTION_MAX_CHARS || containsFollowUpHint(currentQuestion);
        if (followUp && previousQuestion != null && !previousQuestion.isBlank()) {
            return previousQuestion + "\n" + currentQuestion;
        }
        return currentQuestion;
    }

    private boolean containsFollowUpHint(String question) {
        for (String hint : FOLLOW_UP_HINTS) {
            if (question.contains(hint)) {
                return true;
            }
        }
        return false;
    }
}
