package know.engine.common;

/**
 * 请求级追踪上下文：RAG 管道在弹性线程池执行，检索/重排等阶段组件是单例、无法按请求传参，
 * 因此用 ThreadLocal 携带 traceId（= 本轮用户消息 messageId），供 {@link StageLogger} 自动取用。
 * 由 ChatService 在 RAG 管道入口 set、出口 clear。
 */
public final class TraceContext {

    private static final ThreadLocal<String> TRACE_ID = new ThreadLocal<>();

    private TraceContext() {
    }

    public static void set(String traceId) {
        TRACE_ID.set(traceId);
    }

    public static String get() {
        return TRACE_ID.get();
    }

    public static String getOrDefault() {
        String traceId = TRACE_ID.get();
        return traceId == null ? "-" : traceId;
    }

    public static void clear() {
        TRACE_ID.remove();
    }
}
