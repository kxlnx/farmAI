package know.engine.document.service;

/**
 * 文档版本清理服务
 * 负责清理旧版本的分段和向量数据（影子更新收尾）
 */
public interface DocumentCleanupService {

    /**
     * 清理指定文档的旧版本数据
     * 将非当前版本中仍处于 VECTOR_STORED 的版本失效（清理 ES 向量并降级状态），
     * MySQL 分段保留以支持版本切换，保留当前版本数据
     *
     * @param docId            文档ID
     * @param currentVersionId 当前激活版本ID
     */
    boolean cleanupOldVersionData(Long docId, Long currentVersionId);
}
