package know.engine.common;

import jakarta.annotation.PostConstruct;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.context.annotation.Configuration;

/**
 * 阶段结构化日志开关：know-engine.stage-log.enabled（默认 true）
 * 评测/排查时全量输出，线上可置 false 关闭。
 */
@Configuration
public class StageLogConfig {

    @Value("${know-engine.stage-log.enabled:true}")
    private boolean enabled;

    @PostConstruct
    public void init() {
        StageLogger.setEnabled(enabled);
    }
}
