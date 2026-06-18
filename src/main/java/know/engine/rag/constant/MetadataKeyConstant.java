package know.engine.rag.constant;

/**
 * 元数据的键常量
 */
public class MetadataKeyConstant {
    /**
     * 文件名称
     */
    public static final String FILE_NAME = "fileName";


    public static final String DOC_ID = "docId";

    public static final String CHUNK_ID = "chunkId";

    public static final String EMBEDDING_ID = "EMBEDDING_ID";

    /**
     * 父块ID
     */
    public static final String PARENT_CHUNK_ID = "parentChunkId";

    /**
     * 头级别
     */
    public static final String HEADER_LEVEL = "headerLevel";

    /**
     * 文件地址
     */
    public static final String URL = "url";

    /**
     * 文件版本
     */
    public static final String VERSION = "version";

    /**
     * 分类
     */
    public static final String CATEGORY = "category";

    /**
     * 摘要
     */
    public static final String SUMMARY = "summary";

    /**
     * 关键字
     */
    public static final String KEYWORDS = "keywords";

    /**
     * 跳过embedding标记，true表示不需要做embedding
     */
    public static final String SKIP_EMBEDDING = "skipEmbedding";

    /**
     * RAG 检索来源，取值见 {@link know.engine.chat.constant.RetrievalSource}
     */
    public static final String RETRIEVAL_SOURCE = "retrievalSource";

    /**
     * 补救检索标记：门 2 判 0 条后走关键词 BM25 补救命中的片段为 "true"
     */
    public static final String RECHECK = "recheck";

    /**
     * 块类型：text / table / figure，用于检索后分流处理
     */
    public static final String BLOCK_TYPE = "blockType";

    public static final String BLOCK_TYPE_TEXT = "text";
    public static final String BLOCK_TYPE_TABLE = "table";
    public static final String BLOCK_TYPE_FIGURE = "figure";

    /**
     * 图片在 MinIO 上的地址，命中 figure 块后用它把原图作为多模态输入回传给模型
     */
    public static final String IMAGE_URL = "imageUrl";

    /**
     * 图/表的稳定标识，用于命中任一分片后回捞同组内容
     */
    public static final String FIGURE_ID = "figureId";
    public static final String TABLE_ID = "tableId";

    /**
     * 图注/表注原文
     */
    public static final String CAPTION = "caption";

    /**
     * 图注来源：md（从 md 邻接文本绑定）/ content_list / fallback（图 N）
     */
    public static final String CAPTION_SOURCE = "captionSource";

    /**
     * 图片地址列表（JSON 数组字符串，多子图时可能有多个）
     */
    public static final String IMAGE_URLS = "imageUrls";

    /**
     * VLM 生成的图片完整描述（不参与检索，命中图片块后回捞给模型）
     */
    public static final String FULL_DESCRIPTION = "fullDescription";

    /**
     * 图片所属章节路径：一级标题 > 二级标题 > ...
     */
    public static final String SECTION_PATH = "sectionPath";

    /**
     * 分段在文档内的顺序号（= position），用于按 ±1 回捞前后文
     */
    public static final String CHUNK_ORDER = "chunkOrder";

    /**
     * 文档内全局位置（与 chunkOrder 同值，语义更明确，回捞时按它取窗口）
     */
    public static final String POSITION = "position";

    /**
     * 前一个文本块的 chunkId（阅读顺序上的直接前驱）
     */
    public static final String PREV_CHUNK_ID = "prevChunkId";

    /**
     * 后一个文本块的 chunkId（阅读顺序上的直接后继）
     */
    public static final String NEXT_CHUNK_ID = "nextChunkId";

    /**
     * 章节唯一标识：由文档标题 + 章节路径生成，用于按 section 回捞
     */
    public static final String SECTION_ID = "sectionId";

    /**
     * 图片前文（入库时从 content_list 元素顺序截取，最多 400 字）
     */
    public static final String CONTEXT_BEFORE = "contextBefore";

    /**
     * 图片后文（入库时从 content_list 元素顺序截取，最多 400 字）
     */
    public static final String CONTEXT_AFTER = "contextAfter";

    /**
     * 回捞出来的上下文块类型
     */
    public static final String BLOCK_TYPE_CONTEXT = "context";

    /**
     * 页码（MinerU 的 page_idx，从 0 开始）
     */
    public static final String PAGE_IDX = "pageIdx";
}
