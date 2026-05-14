package know.engine.document.service.impl;

import know.engine.document.constant.DocumentStatus;
import know.engine.document.entity.DocumentVersion;
import know.engine.document.service.DocumentCleanupService;
import know.engine.document.service.DocumentService;
import know.engine.document.service.DocumentVersionService;
import com.baomidou.mybatisplus.core.conditions.query.QueryWrapper;
import lombok.extern.slf4j.Slf4j;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Service;

import java.util.List;

/**
 * 文档版本清理服务实现
 * 负责清理旧版本向量并使其失效，保留当前版本数据
 */
@Slf4j
@Service
public class DocumentCleanupServiceImpl implements DocumentCleanupService {

    @Autowired
    private DocumentService documentService;

    @Autowired
    private DocumentVersionService documentVersionService;

    @Override
    public boolean cleanupOldVersionData(Long docId, Long currentVersionId) {
        log.info("开始清理文档 {} 的旧版本数据（保留 versionId={}）", docId, currentVersionId);

        // 找出仍处于 VECTOR_STORED 的非当前版本，逐个失效（清理 ES 向量并降级状态）
        List<DocumentVersion> staleVersions = documentVersionService.list(new QueryWrapper<DocumentVersion>()
                .eq("doc_id", docId)
                .ne("version_id", currentVersionId)
                .eq("status", DocumentStatus.VECTOR_STORED));

        for (DocumentVersion staleVersion : staleVersions) {
            documentService.deactivateVersion(staleVersion.getVersionId());
            log.info("清理文档 {} 旧版本 {} 的向量与状态完成", docId, staleVersion.getVersionId());
        }
        return true;
    }
}
