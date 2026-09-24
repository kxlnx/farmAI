package know.engine.eval.service;

import com.alibaba.fastjson2.JSON;
import com.alibaba.fastjson2.JSONObject;
import lombok.extern.slf4j.Slf4j;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * 解析层指标接入：读取 evalkit 生成的 metrics.json，供 Java 评测页统一展示。
 *
 * 这样“解析质量（evalkit 离线）”和“检索/生成质量（Java eval）”在同一张报告页里看，
 * 不用来回切两个 HTML。
 */
@Slf4j
@Service
public class ParseMetricsService {

    /** evalkit 最新一次运行的指标文件；可用配置覆盖 */
    @Value("${eval.parse-metrics-path:eval-data/evalkit/reports/run-005/metrics.json}")
    private String metricsPath;

    public Map<String, Object> latest() {
        Map<String, Object> result = new LinkedHashMap<>();
        try {
            Path path = Paths.get(metricsPath);
            result.put("path", path.toAbsolutePath().toString());
            if (!Files.exists(path)) {
                result.put("available", false);
                result.put("message", "metrics.json 不存在，请先运行 evalkit/run_eval.py");
                return result;
            }
            JSONObject json = JSON.parseObject(Files.readString(path));
            result.put("available", true);
            result.put("run", json.get("run"));
            result.put("docs", json.get("docs"));
            result.put("table", json.get("gt_aggregate"));
            result.put("image", json.get("image_aggregate"));
            result.put("text", json.get("text_metrics"));
            result.put("previous", json.get("previous"));
            return result;
        } catch (Exception e) {
            log.warn("读取 evalkit metrics.json 失败: {}", e.getMessage());
            result.put("available", false);
            result.put("message", "读取失败: " + e.getMessage());
            return result;
        }
    }
}
