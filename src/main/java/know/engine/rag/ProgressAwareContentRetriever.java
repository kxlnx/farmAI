package know.engine.rag;

import know.engine.chat.constant.RetrievalSource;
import know.engine.common.TraceContext;
import know.engine.rag.util.RetrievalSourceUtil;
import dev.langchain4j.rag.content.Content;
import dev.langchain4j.rag.content.aggregator.ContentAggregator;
import dev.langchain4j.rag.content.retriever.ContentRetriever;
import dev.langchain4j.rag.query.Query;

import java.util.List;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.function.Consumer;

/**
 * 带进度通知的检索器
 * 在委托执行 {@link ContentRetriever#retrieve} 前发送进度通知，
 * 用于流式返回前端当前处理阶段，减少用户等待焦虑。
 *
 * @see ContentAggregator
 */
public class ProgressAwareContentRetriever implements ContentRetriever {

    private final ContentRetriever delegate;
    private final Consumer<String> progressCallback;
    private final RetrievalSource retrievalSource;

    /**
     * 构造时捕获的 traceId（此时请求线程上 TraceContext 已设置）；
     * LangChain4j 会在自己的线程池里执行检索，因此 retrieve 时需在本线程临时恢复，供阶段日志使用
     */
    private final String traceId;

    /**
     * 确保检索进度只发送一次
     */
    private final AtomicBoolean progressSent = new AtomicBoolean(false);

    public ProgressAwareContentRetriever(ContentRetriever delegate, Consumer<String> progressCallback) {
        this(delegate, progressCallback, null);
    }

    public ProgressAwareContentRetriever(ContentRetriever delegate, Consumer<String> progressCallback, RetrievalSource retrievalSource) {
        this.delegate = delegate;
        this.progressCallback = progressCallback;
        this.retrievalSource = retrievalSource;
        this.traceId = TraceContext.get();
    }

    @Override
    public List<Content> retrieve(Query query) {
        String previous = TraceContext.get();
        if (traceId != null) {
            TraceContext.set(traceId);
        }
        try {
            if (progressCallback != null && progressSent.compareAndSet(false, true)) {
                progressCallback.accept("[PROGRESS]:正在检索知识库内容...");
            }
            List<Content> contents = delegate.retrieve(query);
            if (retrievalSource == null) {
                return contents;
            }
            return RetrievalSourceUtil.tagContents(contents, retrievalSource);
        } finally {
            if (traceId != null) {
                if (previous != null) {
                    TraceContext.set(previous);
                } else {
                    TraceContext.clear();
                }
            }
        }
    }

    public ContentRetriever getDelegate() {
        return delegate;
    }
}
