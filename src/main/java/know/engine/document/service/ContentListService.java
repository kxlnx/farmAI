package know.engine.document.service;

import com.alibaba.fastjson2.JSON;
import com.alibaba.fastjson2.JSONArray;
import com.alibaba.fastjson2.JSONObject;
import know.engine.document.entity.ContentElement;
import know.engine.document.service.FileStorageService;
import lombok.extern.slf4j.Slf4j;
import org.springframework.stereotype.Service;

import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * 读取 MinerU 的 content_list.json。
 *
 * 约定：content_list.json 与转换后的 md 放在同一个 MinIO 目录下
 * （converted/<标题>/content_list.json），切分时由 md 的 URL 推导出来。
 *
 * 设计原则：读不到就返回空列表，切分退回原来的纯文本链路，绝不阻塞主流程。
 */
@Slf4j
@Service
public class ContentListService {

    private static final String CONTENT_LIST_FILE = "content_list.json";

    private final FileStorageService fileStorageService;

    public ContentListService(FileStorageService fileStorageService) {
        this.fileStorageService = fileStorageService;
    }

    /**
     * 加载 content_list.json；不存在或解析失败都返回空列表。
     *
     * @param convertedDocUrl 转换后 md 的 URL
     */
    public List<ContentElement> load(String convertedDocUrl) {
        if (convertedDocUrl == null || convertedDocUrl.isBlank()) {
            return Collections.emptyList();
        }
        String objectName = toContentListObjectName(convertedDocUrl);
        if (objectName == null) {
            return Collections.emptyList();
        }
        try (InputStream in = fileStorageService.downloadFile(objectName)) {
            String json = new String(in.readAllBytes(), StandardCharsets.UTF_8);
            return parse(json);
        } catch (Exception e) {
            // 老文档没有 content_list.json，属于正常情况，debug 即可
            log.debug("未找到或无法解析 content_list.json: {}", objectName);
            return Collections.emptyList();
        }
    }

    /**
     * 由 md 的 URL 推导同目录下的 content_list.json 对象名。
     * 例：converted/排障手册/排障手册.md → converted/排障手册/content_list.json
     */
    private String toContentListObjectName(String convertedDocUrl) {
        int idx = convertedDocUrl.indexOf("/converted/");
        if (idx < 0) {
            return null;
        }
        String objectName = convertedDocUrl.substring(idx + 1);
        int slash = objectName.lastIndexOf('/');
        if (slash < 0) {
            return null;
        }
        return objectName.substring(0, slash + 1) + CONTENT_LIST_FILE;
    }

    /**
     * 解析 content_list.json。
     * 兼容两种形态：顶层是数组，或顶层是对象、内部含数组字段。
     */
    List<ContentElement> parse(String json) {
        JSONArray array = null;
        try {
            array = JSON.parseArray(json);
        } catch (Exception ignored) {
            // 落到对象形态
        }
        if (array == null) {
            try {
                JSONObject obj = JSON.parseObject(json);
                if (obj != null) {
                    for (String key : new String[]{"content_list", "items", "elements"}) {
                        JSONArray candidate = obj.getJSONArray(key);
                        if (candidate != null) {
                            array = candidate;
                            break;
                        }
                    }
                }
            } catch (Exception e) {
                return Collections.emptyList();
            }
        }
        if (array == null) {
            return Collections.emptyList();
        }

        List<ContentElement> result = new ArrayList<>(array.size());
        for (int i = 0; i < array.size(); i++) {
            Object raw = array.get(i);
            // 兼容 content_list_v2（数组套数组）：不是对象就跳过，避免整份解析失败
            if (!(raw instanceof JSONObject item)) {
                continue;
            }
            // MinerU 跨页表格合并后可能残留空 table 元素，跳过以保证 md 表格顺序与 metadata 对齐
            if ("table".equalsIgnoreCase(item.getString("type"))
                    && (item.getString("table_body") == null || item.getString("table_body").isBlank())) {
                continue;
            }
            result.add(new ContentElement(
                    item.getString("type"),
                    item.getString("text"),
                    firstOf(item, "img_caption", "table_caption", "caption"),
                    item.getString("img_path"),
                    item.getString("table_body"),
                    item.getInteger("page_idx"),
                    toIntegerList(item.get("bbox"))
            ));
        }
        return result;
    }

    /**
     * 兼容 fastjson2：bbox 可能是 JSONArray 或 List，统一转为整数列表。
     */
    private List<Integer> toIntegerList(Object value) {
        if (value == null) {
            return null;
        }
        if (value instanceof JSONArray array) {
            List<Integer> list = new ArrayList<>(array.size());
            for (int i = 0; i < array.size(); i++) {
                Object item = array.get(i);
                if (item instanceof Number number) {
                    list.add(number.intValue());
                } else if (item != null) {
                    try {
                        list.add(Integer.parseInt(item.toString().trim()));
                    } catch (NumberFormatException ignored) {
                        // 非数字元素直接跳过
                    }
                }
            }
            return list;
        }
        if (value instanceof List<?> list) {
            List<Integer> result = new ArrayList<>(list.size());
            for (Object item : list) {
                if (item instanceof Number number) {
                    result.add(number.intValue());
                } else if (item != null) {
                    try {
                        result.add(Integer.parseInt(item.toString().trim()));
                    } catch (NumberFormatException ignored) {
                        // 非数字元素直接跳过
                    }
                }
            }
            return result;
        }
        return null;
    }

    /**
     * 依次尝试多个 caption 字段，取第一个非空的数组/字符串，拼成一段文本。
     */
    private String firstOf(JSONObject item, String... keys) {
        for (String key : keys) {
            Object value = item.get(key);
            String caption = joinCaption(value);
            if (caption != null && !caption.isBlank()) {
                return caption;
            }
        }
        return null;
    }

    private String joinCaption(Object value) {
        if (value == null) {
            return null;
        }
        if (value instanceof String s) {
            return s;
        }
        JSONArray arr = null;
        try {
            arr = (JSONArray) value;
        } catch (Exception ignored) {
            return String.valueOf(value);
        }
        if (arr == null || arr.isEmpty()) {
            return null;
        }
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < arr.size(); i++) {
            String part = arr.getString(i);
            if (part == null || part.isBlank()) {
                continue;
            }
            if (sb.length() > 0) {
                sb.append(' ');
            }
            sb.append(part.trim());
        }
        return sb.toString();
    }
}