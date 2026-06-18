package know.engine.rag.context;

import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.input.PromptTemplate;
import know.engine.ai.constant.PromptResources;
import know.engine.ai.prompt.PromptService;
import lombok.extern.slf4j.Slf4j;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.beans.factory.annotation.Qualifier;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Component;

import java.util.HashMap;
import java.util.Map;

/**
 * Anthropic Contextual Retrieval：给 chunk 生成"上下位前缀"（50~100 字）。
 *
 * 只做一件事：文档全文 + 当前 chunk → 一句说明它"在文档哪里、讲什么"的上下文。
 * 前缀在入库时拼到 chunk 正文最前面，embedding 与 BM25 都索引带前缀文本；
 * 不需要新表、不需要新字段、不需要问答时回捞。
 */
@Slf4j
@Component
public class ChunkContextualizer {

    @Autowired
    @Qualifier("openAiChatModel")
    private ChatModel chatModel;

    @Autowired
    private PromptService promptService;

    /** 总开关：关掉则回退到原 chunk 文本 */
    @Value("${rag.contextual.enabled:true}")
    private boolean enabled;

    /** 文档全文最多喂多少字符，避免 prompt 过长（默认取前 2 万字） */
    @Value("${rag.contextual.max-document-chars:20000}")
    private int maxDocumentChars;

    /** 前缀最长保留多少字符，防止模型啰嗦 */
    @Value("${rag.contextual.max-prefix-chars:200}")
    private int maxPrefixChars;

    public boolean isEnabled() {
        return enabled;
    }

    /**
     * 生成 chunk 的上下位前缀；失败或关闭时返回空串，调用方直接使用原文本。
     */
    public String generate(String documentText, String chunkText) {
        if (!enabled || documentText == null || documentText.isBlank()
                || chunkText == null || chunkText.isBlank()) {
            return "";
        }
        try {
            String document = truncate(documentText, Math.max(1000, maxDocumentChars));
            String chunk = truncate(chunkText, 4000);
            PromptTemplate template = promptService.getPromptTemplate(PromptResources.CONTEXTUAL_RETRIEVAL);
            Map<String, Object> variables = new HashMap<>();
            variables.put("document", document);
            variables.put("chunk", chunk);
            String prompt = template.apply(variables).text();
            String prefix = chatModel.chat(prompt);
            if (prefix == null) {
                return "";
            }
            prefix = prefix.replaceAll("\\s+", " ").trim();
            if (prefix.isEmpty()) {
                return "";
            }
            return truncate(prefix, Math.max(50, maxPrefixChars));
        } catch (Exception e) {
            log.warn("chunk 上下文前缀生成失败，使用原文本: {}", e.getMessage());
            return "";
        }
    }

    private String truncate(String text, int maxChars) {
        if (text == null) {
            return "";
        }
        return text.length() <= maxChars ? text : text.substring(0, maxChars);
    }
}
