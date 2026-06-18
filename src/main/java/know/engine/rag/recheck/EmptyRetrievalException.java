package know.engine.rag.recheck;

/**
 * 门 2 判 0 条且补救检索仍无结果时抛出，表示本轮不应再调用大模型生成。
 *
 * <p>由 {@link RecheckingContentAggregator} 在补救阶段抛出，
 * {@link know.engine.chat.service.ChatService} 捕获后直接返回兜底话术并结束本轮流式输出。</p>
 */
public class EmptyRetrievalException extends RuntimeException {

    public EmptyRetrievalException(String message) {
        super(message);
    }

    public EmptyRetrievalException(String message, Throwable cause) {
        super(message, cause);
    }
}
