package know.engine.common;

import com.fasterxml.jackson.databind.ObjectMapper;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * 阶段结构化日志（一行一条 JSON），用于 RAG 链路 BadCase 事后归因：
 * traceId 贯穿全链路，按 traceId 拼出「查询改写 → 双路检索 → RRF 融合 → BGE 重排 → 扩窗 → 生成」
 * 各阶段的输入/输出/参数/耗时，不改代码、不用断点即可定位问题出在哪一段。
 *
 * 用法：
 *   StageLogger.stage("rerank").kv("threshold", -2.5).kv("kept", ids).latency().log();
 *   traceId 默认取 {@link TraceContext}（请求线程内自动携带），也可显式传入。
 *
 * 开关：know-engine.stage-log.enabled（默认 true），评测/排查时全量开，线上可关。
 */
public final class StageLogger {

    private static final Logger log = LoggerFactory.getLogger("STAGE");
    private static final ObjectMapper MAPPER = new ObjectMapper();
    private static volatile boolean enabled = true;

    private StageLogger() {
    }

    public static void setEnabled(boolean value) {
        enabled = value;
    }

    public static boolean isEnabled() {
        return enabled;
    }

    public static Event stage(String stage) {
        return new Event(TraceContext.getOrDefault(), stage);
    }

    public static Event stage(String traceId, String stage) {
        return new Event(traceId == null || traceId.isBlank() ? TraceContext.getOrDefault() : traceId, stage);
    }

    public static final class Event {

        private final String traceId;
        private final String stage;
        private final Map<String, Object> fields = new LinkedHashMap<>();
        private final long startNanos = System.nanoTime();

        private Event(String traceId, String stage) {
            this.traceId = traceId;
            this.stage = stage;
        }

        public Event kv(String key, Object value) {
            fields.put(key, value);
            return this;
        }

        /**
         * 记录从创建 Event 到 log() 的耗时（毫秒）
         */
        public Event latency() {
            fields.put("latencyMs", (System.nanoTime() - startNanos) / 1_000_000);
            return this;
        }

        public void log() {
            if (!enabled) {
                return;
            }
            Map<String, Object> line = new LinkedHashMap<>();
            line.put("traceId", traceId);
            line.put("stage", stage);
            line.putAll(fields);
            try {
                log.info(MAPPER.writeValueAsString(line));
            } catch (Exception e) {
                log.info("{\"traceId\":\"{}\",\"stage\":\"{}\",\"error\":\"json serialize failed\"}", traceId, stage);
            }
        }
    }
}
