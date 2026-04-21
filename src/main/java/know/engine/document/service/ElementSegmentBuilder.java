package know.engine.document.service;

import com.alibaba.fastjson2.JSON;
import dev.langchain4j.data.document.Metadata;
import dev.langchain4j.data.segment.TextSegment;
import know.engine.document.entity.ContentElement;
import know.engine.rag.constant.MetadataKeyConstant;
import lombok.extern.slf4j.Slf4j;
import org.springframework.stereotype.Component;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * 把 Markdown 里的表格和图片"摘"出来，各自变成独立片段。
 *
 * 图片块 v2（支撑检索引擎回捞）：
 * - 图注：优先从 md 图片行前后邻接的"图X/Figure X"文本绑定，绑定不到才退回 content_list caption / "图 N"；
 * - 章节路径：从 md 标题栈推出来，写进 metadata，供检索/注入补语境；
 * - 检索文本只放"文档名 + 章节 + 图号 + 图注 + VLM 描述摘要"，完整描述放 metadata.fullDescription，
 *   命中后由 FigureContextAssembler 回读，避免检索块被长描述稀释。
 */
@Slf4j
@Component
public class ElementSegmentBuilder {

    /** 表格：非贪婪匹配到第一个 </table> */
    private static final Pattern TABLE_PATTERN =
            Pattern.compile("<table[^>]*>.*?</table>", Pattern.DOTALL | Pattern.CASE_INSENSITIVE);

    /** 图片：![alt](url) */
    private static final Pattern IMAGE_PATTERN =
            Pattern.compile("!\\[(.*?)]\\(([^)]+)\\)", Pattern.DOTALL);

    private static final Pattern ROW_PATTERN =
            Pattern.compile("<tr[^>]*>(.*?)</tr>", Pattern.DOTALL | Pattern.CASE_INSENSITIVE);

    private static final Pattern CELL_PATTERN =
            Pattern.compile("<t[dh][^>]*>(.*?)</t[dh]>", Pattern.DOTALL | Pattern.CASE_INSENSITIVE);

    /** 带属性的单元格：<td rowspan=2 colspan=2>...</td> */
    private static final Pattern CELL_WITH_ATTR_PATTERN =
            Pattern.compile("<t[dh]([^>]*)>(.*?)</t[dh]>", Pattern.DOTALL | Pattern.CASE_INSENSITIVE);

    /** 数字/百分比：用于判断某一行更像表头还是数据 */
    private static final Pattern NUMBER_PATTERN =
            Pattern.compile("^[-+]?\\d+(?:\\.\\d+)?%?$");

    /** 表格网格：展开 rowspan/colspan 后的二维数据 + 列名 + 表头行数 */
    private static final class Grid {
        private final List<List<String>> rows = new ArrayList<>();
        private final List<String> labels = new ArrayList<>();
        private int headerRows = 1;
    }

    /** 单元格在原始 HTML 中的位置和 span */
    private static final class CellOrigin {
        private final String text;
        private final int rowspan;
        private final int colspan;
        private final boolean header;
        private int row;
        private int col;

        private CellOrigin(String text, int rowspan, int colspan, boolean header) {
            this.text = text;
            this.rowspan = Math.max(1, rowspan);
            this.colspan = Math.max(1, colspan);
            this.header = header;
        }
    }

    private static final Pattern TAG_PATTERN = Pattern.compile("<[^>]+>");

    /** Markdown 标题：1~6 级 */
    private static final Pattern HEADING_PATTERN = Pattern.compile("^(#{1,6})\\s+(.+)$");

    /** 图注行：图 3-2 / 图3 / Figure 3 / Fig. 3 开头 */
    private static final Pattern CAPTION_LINE_PATTERN =
            Pattern.compile("^(?:\\*\\*)?\\s*(图|figure|fig\\.?)\\s*\\d+", Pattern.CASE_INSENSITIVE);

    /** 表注行：表 3 / 表3-2 / Table 3 开头（Markdown 管道表用） */
    private static final Pattern TABLE_CAPTION_LINE_PATTERN =
            Pattern.compile("^(?:\\*\\*)?\\s*(表|table)\\s*\\d+", Pattern.CASE_INSENSITIVE);

    /** Markdown 管道表分隔行单元格：--- / :--- / ---: / :---: */
    private static final Pattern PIPE_SEPARATOR_CELL_PATTERN =
            Pattern.compile("^:?-{3,}:?$");

    /** 单个表格片段的字数上限，超过就只保留前若干行（避免一个块撑爆注入预算） */
    private static final int MAX_TABLE_SEGMENT_CHARS = 3000;

    /** 参与检索的图片块文本上限（完整描述放 metadata，不参与检索） */
    private static final int MAX_SEARCH_TEXT_CHARS = 2000;

    /**
     * 抽取结果：带占位符的正文 + 占位符 → 元素片段。
     * 占位符会被 DocumentProcessServiceImpl 在原位替换成表格/图片片段，
     * 这样切分后的 chunk 顺序 = 文档阅读顺序，前后块指针才有意义。
     */
    public record Extraction(String textWithPlaceholders, Map<String, TextSegment> elementSegments) {
    }

    public static final String PLACEHOLDER_PREFIX = "@@EL_";
    public static final String PLACEHOLDER_SUFFIX = "@@";

    /**
     * 兼容老调用：没有文档标题时也能跑，只是检索文本里不带文档名。
     */
    public Extraction extract(String mdContent, List<ContentElement> elements) {
        return extract(mdContent, elements, null);
    }

    /**
     * @param mdContent  转换后的 Markdown 全文
     * @param elements   content_list.json 解析结果，可为空（老文档）
     * @param docTitle   文档标题，用于图片块的检索前缀
     */
    public Extraction extract(String mdContent, List<ContentElement> elements, String docTitle) {
        if (mdContent == null || mdContent.isBlank()) {
            return new Extraction("", Map.of());
        }
        List<ContentElement> tables = filterByType(elements, true);
        List<ContentElement> images = filterByType(elements, false);

        Map<String, TextSegment> elementSegments = new LinkedHashMap<>();

        // 1. 表格：抽出、编号、转成独立片段；原位置留下占位符
        Matcher tableMatcher = TABLE_PATTERN.matcher(mdContent);
        StringBuilder afterTable = new StringBuilder();
        int tableIndex = 0;
        while (tableMatcher.find()) {
            String tableHtml = tableMatcher.group();
            ContentElement meta = pick(tables, tableIndex);
            tableIndex++;
            String placeholder = PLACEHOLDER_PREFIX + "T_" + tableIndex + PLACEHOLDER_SUFFIX;
            elementSegments.put(placeholder, buildTableSegment(tableHtml, meta, tableIndex));
            tableMatcher.appendReplacement(afterTable, Matcher.quoteReplacement("\n" + placeholder + "\n"));
        }
        tableMatcher.appendTail(afterTable);

        // 2. Markdown 管道表：| 表头 | ... | + |---|---|；同样原位替换成占位符
        //    MinerU 产物是 HTML 表，这里主要覆盖用户直接上传的 .md 文件
        String body = extractPipeTables(afterTable.toString(), tableIndex, elementSegments);
        tableIndex = countTablePlaceholders(elementSegments);

        // 3. 图片：抽出、编号、绑定图注/章节、转成独立片段；原位置留下占位符
        // content_list 的图片元素索引：按“元素阅读顺序 + 同页”绑定图注，比 md 行号可靠
        List<Integer> imageElementIndexes = new ArrayList<>();
        if (elements != null) {
            for (int i = 0; i < elements.size(); i++) {
                if (elements.get(i).isImage()) {
                    imageElementIndexes.add(i);
                }
            }
        }

        Matcher imageMatcher = IMAGE_PATTERN.matcher(body);
        StringBuilder afterImage = new StringBuilder();
        String[] lines = body.split("\\R", -1);
        int imageIndex = 0;
        while (imageMatcher.find()) {
            String alt = imageMatcher.group(1) == null ? "" : imageMatcher.group(1).trim();
            String url = imageMatcher.group(2) == null ? "" : imageMatcher.group(2).trim();
            ContentElement meta = pick(images, imageIndex);

            int offset = imageMatcher.start();
            int lineIndex = countLines(body, offset);
            String mdCaption = findCaption(lines, lineIndex);
            String sectionPath = sectionPath(body.substring(0, offset));
            Integer imageElementIndex = imageIndex < imageElementIndexes.size()
                    ? imageElementIndexes.get(imageIndex) : null;
            imageIndex++;
            Caption caption = resolveCaption(elements, imageElementIndex, mdCaption);
            String placeholder = PLACEHOLDER_PREFIX + "F_" + imageIndex + PLACEHOLDER_SUFFIX;
            elementSegments.put(placeholder,
                    buildFigureSegment(alt, url, meta, imageIndex, docTitle, sectionPath, caption));

            imageMatcher.appendReplacement(afterImage, Matcher.quoteReplacement("\n" + placeholder + "\n"));
        }
        imageMatcher.appendTail(afterImage);

        log.info("元素抽取完成：表格 {} 个，图片 {} 个，content_list 元素 {} 个",
                tableIndex, imageIndex, elements == null ? 0 : elements.size());

        return new Extraction(afterImage.toString(), elementSegments);
    }

    /**
     * 表格片段：块首是"表名 + 列数"，随后是键值化后的行。
     */
    private TextSegment buildTableSegment(String tableHtml, ContentElement meta, int seq) {
        Grid grid = parseGrid(tableHtml);
        String caption = meta != null && meta.caption() != null && !meta.caption().isBlank()
                ? meta.caption().trim()
                : "表 " + seq;
        return renderTableRows(grid.rows, grid.labels, grid.headerRows, caption, seq, meta);
    }

    /**
     * 按行渲染表格片段（HTML 表和 Markdown 管道表共用）。
     */
    private TextSegment renderTableRows(List<List<String>> rows, List<String> labels, int headerRows,
                                        String caption, int seq, ContentElement meta) {
        int cols = labels != null && !labels.isEmpty()
                ? labels.size()
                : (rows.isEmpty() ? 0 : rows.get(0).size());
        List<String> header = labels != null && !labels.isEmpty()
                ? labels
                : (rows.isEmpty() ? List.of() : rows.get(0));
        int startRow = labels != null && !labels.isEmpty() ? Math.max(1, headerRows) : 1;

        StringBuilder sb = new StringBuilder();
        sb.append("【").append(caption).append("｜").append(cols).append(" 列】");

        if (!rows.isEmpty()) {
            for (int r = startRow; r < rows.size(); r++) {
                List<String> row = rows.get(r);
                StringBuilder line = new StringBuilder();
                for (int c = 0; c < row.size(); c++) {
                    String value = row.get(c);
                    if (value == null || value.isBlank()) {
                        continue;
                    }
                    String key = c < header.size() ? header.get(c) : "列" + (c + 1);
                    if (line.length() > 0) {
                        line.append("；");
                    }
                    line.append(key).append("：").append(value);
                }
                if (line.length() > 0) {
                    sb.append('\n').append(line);
                }
                if (sb.length() > MAX_TABLE_SEGMENT_CHARS) {
                    sb.append('\n').append("（表格过长，已截断）");
                    break;
                }
            }
        }

        Map<String, Object> metadata = new HashMap<>();
        metadata.put(MetadataKeyConstant.BLOCK_TYPE, MetadataKeyConstant.BLOCK_TYPE_TABLE);
        metadata.put(MetadataKeyConstant.TABLE_ID, "tbl-" + seq);
        metadata.put(MetadataKeyConstant.CAPTION, caption);
        if (meta != null && meta.pageIdx() != null) {
            metadata.put(MetadataKeyConstant.PAGE_IDX, meta.pageIdx());
        }
        return TextSegment.from(sb.toString(), Metadata.from(metadata));
    }

    /**
     * 把 Markdown 管道表抽出来、原位换成占位符。
     * 覆盖直接上传的 .md（MinerU 的 PDF/Word 产物是 HTML 表，走上面的正则）。
     */
    private String extractPipeTables(String body, int startIndex, Map<String, TextSegment> elementSegments) {
        String[] lines = body.split("\\R", -1);
        List<String> output = new ArrayList<>(lines.length);
        int seq = startIndex;
        int i = 0;
        while (i < lines.length) {
            if (isPipeTableStart(lines, i)) {
                int tableStart = i;
                List<List<String>> rows = new ArrayList<>();
                rows.add(parsePipeRow(lines[i]));
                i += 2; // 跳过表头行 + 分隔行
                while (i < lines.length && isPipeRow(lines[i]) && !isPipeSeparatorRow(lines[i])) {
                    rows.add(parsePipeRow(lines[i]));
                    i++;
                }
                seq++;
                String caption = findPipeTableCaption(lines, tableStart, seq);
                String placeholder = PLACEHOLDER_PREFIX + "T_" + seq + PLACEHOLDER_SUFFIX;
                elementSegments.put(placeholder, renderTableRows(rows, null, 1, caption, seq, null));
                output.add("");
                output.add(placeholder);
                output.add("");
            } else {
                output.add(lines[i]);
                i++;
            }
        }
        return String.join("\n", output);
    }

    /** 判断第 index 行是否是管道表表头（下一行必须是 |---|---| 分隔行）。 */
    private boolean isPipeTableStart(String[] lines, int index) {
        if (index < 0 || index + 1 >= lines.length) {
            return false;
        }
        String header = lines[index] == null ? "" : lines[index].trim();
        String separator = lines[index + 1] == null ? "" : lines[index + 1].trim();
        if (!header.contains("|") || !separator.contains("|")) {
            return false;
        }
        // 兼容不写首尾竖线的表（a | b / ---|--- 也算）
        if (parsePipeRow(header).size() < 2) {
            return false;
        }
        List<String> cells = parsePipeRow(separator);
        if (cells.isEmpty()) {
            return false;
        }
        for (String cell : cells) {
            if (!PIPE_SEPARATOR_CELL_PATTERN.matcher(cell).matches()) {
                return false;
            }
        }
        return true;
    }

    /** 是否是管道表的数据行（至少 2 列，且不是分隔行）。 */
    private boolean isPipeRow(String line) {
        String text = line == null ? "" : line.trim();
        if (text.isEmpty() || !text.contains("|")) {
            return false;
        }
        if (parsePipeRow(text).size() < 2) {
            return false;
        }
        return !isPipeSeparatorRow(text);
    }

    /** 是否是 |---|:---:|---:| 这种分隔行。 */
    private boolean isPipeSeparatorRow(String line) {
        List<String> cells = parsePipeRow(line);
        if (cells.isEmpty()) {
            return false;
        }
        for (String cell : cells) {
            if (!PIPE_SEPARATOR_CELL_PATTERN.matcher(cell).matches()) {
                return false;
            }
        }
        return true;
    }

    /** 拆一行管道表：去掉首尾 |，按 | 切分；单元格复用 cleanCell。 */
    private List<String> parsePipeRow(String line) {
        String text = line == null ? "" : line.trim();
        if (text.startsWith("|")) {
            text = text.substring(1);
        }
        if (text.endsWith("|")) {
            text = text.substring(0, text.length() - 1);
        }
        String[] parts = text.split("\\|", -1);
        List<String> cells = new ArrayList<>(parts.length);
        for (String part : parts) {
            cells.add(cleanCell(part.replace("\\|", "|")));
        }
        return cells;
    }

    /** 管道表表注：往上看最近一个非空行，命中"表 X / Table X"就采用，否则兜底"表 seq"。 */
    private String findPipeTableCaption(String[] lines, int tableStart, int seq) {
        for (int i = tableStart - 1; i >= 0; i--) {
            String line = lines[i] == null ? "" : lines[i].trim();
            if (line.isEmpty()) {
                continue;
            }
            if (TABLE_CAPTION_LINE_PATTERN.matcher(line).find()) {
                return line;
            }
            break;
        }
        return "表 " + seq;
    }

    /** 当前已抽取的表格占位符数量（HTML 表 + 管道表），用于日志/编号。 */
    private int countTablePlaceholders(Map<String, TextSegment> elementSegments) {
        int count = 0;
        for (String key : elementSegments.keySet()) {
            if (key.startsWith(PLACEHOLDER_PREFIX + "T_")) {
                count++;
            }
        }
        return count;
    }

    /**
     * 图片片段（v2）：
     * 检索文本 = 文档名 + 章节路径 + 图号 + 图注 + 描述（Contextual Retrieval 前缀）；
     * 图注、章节、图片地址放 metadata；前后文不预存，问答时按 prev/next 指针 + position 回捞。
     */
    private TextSegment buildFigureSegment(String alt, String url, ContentElement meta, int seq,
                                           String docTitle, String sectionPath, Caption captionInfo) {
        String caption = captionInfo == null ? null : captionInfo.text();
        String captionSource = captionInfo == null ? null : captionInfo.source();
        if (caption == null || caption.isBlank()) {
            caption = meta != null && meta.caption() != null && !meta.caption().isBlank()
                    ? meta.caption().trim() : "图 " + seq;
            captionSource = caption.startsWith("图 ") ? "fallback" : "content_list";
        }
        if (captionSource == null || captionSource.isBlank()) {
            captionSource = "fallback";
        }

        StringBuilder prefix = new StringBuilder("【");
        if (docTitle != null && !docTitle.isBlank()) {
            prefix.append(docTitle.trim()).append(" > ");
        }
        if (sectionPath != null && !sectionPath.isBlank()) {
            prefix.append(sectionPath).append(" > ");
        }
        prefix.append("图").append(seq).append("｜").append(caption).append("】");

        String searchText = prefix + " " + (alt == null ? "" : alt);
        if (searchText.length() > MAX_SEARCH_TEXT_CHARS) {
            searchText = searchText.substring(0, MAX_SEARCH_TEXT_CHARS);
        }

        Map<String, Object> metadata = new HashMap<>();
        metadata.put(MetadataKeyConstant.BLOCK_TYPE, MetadataKeyConstant.BLOCK_TYPE_FIGURE);
        metadata.put(MetadataKeyConstant.IMAGE_URL, url);
        metadata.put(MetadataKeyConstant.IMAGE_URLS, JSON.toJSONString(List.of(url)));
        metadata.put(MetadataKeyConstant.FIGURE_ID, "fig-" + seq);
        metadata.put(MetadataKeyConstant.CAPTION, caption);
        metadata.put(MetadataKeyConstant.CAPTION_SOURCE, captionSource);
        metadata.put(MetadataKeyConstant.FULL_DESCRIPTION, alt == null ? "" : alt);
        if (sectionPath != null && !sectionPath.isBlank()) {
            metadata.put(MetadataKeyConstant.SECTION_PATH, sectionPath);
            String sectionSeed = (docTitle == null ? "" : docTitle) + "|" + sectionPath;
            metadata.put(MetadataKeyConstant.SECTION_ID, "sec-" + Integer.toHexString(sectionSeed.hashCode()));
        }
        if (meta != null && meta.pageIdx() != null) {
            metadata.put(MetadataKeyConstant.PAGE_IDX, meta.pageIdx());
        }
        return TextSegment.from(searchText, Metadata.from(metadata));
    }

    /**
     * 图注绑定：
     * - 优先 content_list：同页前后 1~4 个 text 元素里找“图X / Figure X”；
     * - content_list 不可用或没找到，退回 md 行号启发式。
     * 前后正文不进 metadata —— 由 prev/next 指针 + position 在问答时回捞。
     */
    private Caption resolveCaption(List<ContentElement> elements, Integer imageElementIndex, String mdCaption) {
        if (elements != null && imageElementIndex != null && imageElementIndex >= 0
                && imageElementIndex < elements.size()) {
            ContentElement image = elements.get(imageElementIndex);
            String caption = findContentListCaption(elements, imageElementIndex, image.pageIdx());
            if (caption != null && !caption.isBlank()) {
                return new Caption(caption, "content_list");
            }
        }
        if (mdCaption != null && !mdCaption.isBlank()) {
            return new Caption(mdCaption, "md");
        }
        return new Caption(null, null);
    }

    /**
     * 在 content_list 元素顺序里找图注：同页、前后 1~4 个元素、文本以“图X/Figure X”开头。
     */
    private String findContentListCaption(List<ContentElement> elements, int imageElementIndex, Integer page) {
        for (int distance = 1; distance <= 4; distance++) {
            String before = captionAt(elements, imageElementIndex - distance, page);
            if (before != null) {
                return before;
            }
            String after = captionAt(elements, imageElementIndex + distance, page);
            if (after != null) {
                return after;
            }
        }
        return null;
    }

    private String captionAt(List<ContentElement> elements, int index, Integer page) {
        if (index < 0 || index >= elements.size()) {
            return null;
        }
        ContentElement element = elements.get(index);
        if (element == null || !"text".equals(element.type()) || element.text() == null) {
            return null;
        }
        if (page != null && element.pageIdx() != null && !page.equals(element.pageIdx())) {
            return null;
        }
        String text = element.text().trim();
        return CAPTION_LINE_PATTERN.matcher(text).find() ? text : null;
    }

    private record Caption(String text, String source) {
    }

    /**
     * 找图片前后紧邻的图注行（跳过空行，最多各看 3 行）。
     */
    private String findCaption(String[] lines, int imageLine) {
        for (int i = imageLine - 1, seen = 0; i >= 0 && seen < 3; i--) {
            String line = lines[i] == null ? "" : lines[i].trim();
            if (line.isEmpty()) {
                continue;
            }
            seen++;
            if (CAPTION_LINE_PATTERN.matcher(line).find()) {
                return line;
            }
        }
        for (int i = imageLine + 1, seen = 0; i < lines.length && seen < 3; i++) {
            String line = lines[i] == null ? "" : lines[i].trim();
            if (line.isEmpty()) {
                continue;
            }
            seen++;
            if (CAPTION_LINE_PATTERN.matcher(line).find()) {
                return line;
            }
        }
        return null;
    }

    /**
     * 从 md 前缀里的标题栈推导章节路径：一级 > 二级 > 三级。
     */
    private String sectionPath(String prefix) {
        LinkedHashMap<Integer, String> stack = new LinkedHashMap<>();
        for (String raw : prefix.split("\\R")) {
            String line = raw == null ? "" : raw.trim();
            Matcher matcher = HEADING_PATTERN.matcher(line);
            if (!matcher.find()) {
                continue;
            }
            int level = matcher.group(1).length();
            String title = matcher.group(2).trim();
            stack.keySet().removeIf(existing -> existing >= level);
            stack.put(level, title);
        }
        return String.join(" > ", stack.values());
    }

    private int countLines(String text, int offset) {
        int lines = 0;
        for (int i = 0; i < offset && i < text.length(); i++) {
            if (text.charAt(i) == '\n') {
                lines++;
            }
        }
        return lines;
    }

    /**
     * HTML 表格 → 网格：展开 rowspan/colspan，识别表头行，生成列名。
     * 合并单元格的数据值向下继承（例如“运行”跨两行，两行都带“运行”）。
     */
    private Grid parseGrid(String tableHtml) {
        Grid grid = new Grid();
        if (tableHtml == null || tableHtml.isBlank()) {
            return grid;
        }

        List<List<CellOrigin>> rawRows = new ArrayList<>();
        Matcher rowMatcher = ROW_PATTERN.matcher(tableHtml);
        while (rowMatcher.find()) {
            List<CellOrigin> cells = new ArrayList<>();
            Matcher cellMatcher = CELL_WITH_ATTR_PATTERN.matcher(rowMatcher.group(1));
            while (cellMatcher.find()) {
                String attrs = cellMatcher.group(1);
                String text = cleanCell(cellMatcher.group(2));
                boolean header = cellMatcher.group().toLowerCase(Locale.ROOT).startsWith("<th");
                cells.add(new CellOrigin(
                        text,
                        attrInt(attrs, "rowspan"),
                        attrInt(attrs, "colspan"),
                        header));
            }
            if (!cells.isEmpty()) {
                rawRows.add(cells);
            }
        }
        if (rawRows.isEmpty()) {
            return grid;
        }

        // 按 rowspan/colspan 占位
        Map<Long, CellOrigin> occupied = new HashMap<>();
        for (int r = 0; r < rawRows.size(); r++) {
            int c = 0;
            for (CellOrigin cell : rawRows.get(r)) {
                while (occupied.containsKey(key(r, c))) {
                    c++;
                }
                cell.row = r;
                cell.col = c;
                for (int dr = 0; dr < cell.rowspan; dr++) {
                    for (int dc = 0; dc < cell.colspan; dc++) {
                        occupied.put(key(r + dr, c + dc), cell);
                    }
                }
                c += cell.colspan;
            }
        }

        int rowCount = rawRows.size();
        int colCount = 0;
        for (Long key : occupied.keySet()) {
            colCount = Math.max(colCount, (int) (key % 10000) + 1);
        }
        if (colCount <= 0) {
            return grid;
        }

        for (int r = 0; r < rowCount; r++) {
            List<String> row = new ArrayList<>(colCount);
            for (int c = 0; c < colCount; c++) {
                CellOrigin origin = occupied.get(key(r, c));
                row.add(origin == null || origin.row != r || origin.col != c ? "" : origin.text);
            }
            grid.rows.add(row);
        }

        // 表头行数：优先看 th；没有 th 时看首行是否有 span 且第二行不像数据
        int headerRows = 0;
        for (int r = 0; r < rowCount; r++) {
            boolean allHeader = true;
            boolean hasCell = false;
            for (int c = 0; c < colCount; c++) {
                CellOrigin origin = occupied.get(key(r, c));
                if (origin != null && origin.row == r && origin.col == c) {
                    hasCell = true;
                    if (!origin.header) {
                        allHeader = false;
                        break;
                    }
                }
            }
            if (hasCell && allHeader) {
                headerRows++;
            } else {
                break;
            }
        }
        if (headerRows == 0) {
            boolean firstRowHasSpan = rawRows.get(0).stream()
                    .anyMatch(cell -> cell.rowspan > 1 || cell.colspan > 1);
            headerRows = firstRowHasSpan && rowCount > 1 && !looksLikeDataRow(grid.rows.get(1)) ? 2 : 1;
        }
        headerRows = Math.min(headerRows, Math.max(1, rowCount - 1));
        grid.headerRows = headerRows;

        // 列名：把多层表头按列拼成“指标-本月”
        for (int c = 0; c < colCount; c++) {
            List<String> parts = new ArrayList<>();
            for (int r = 0; r < headerRows; r++) {
                CellOrigin origin = occupied.get(key(r, c));
                if (origin != null && origin.row == r && origin.col == c && !origin.text.isBlank()) {
                    parts.add(origin.text);
                }
            }
            grid.labels.add(parts.isEmpty() ? "列" + (c + 1) : String.join("-", parts));
        }

        // 数据行：rowspan 合并的值向下继承，避免第二行丢“类别”
        for (int r = headerRows; r < rowCount; r++) {
            List<String> row = grid.rows.get(r);
            for (int c = 0; c < colCount; c++) {
                if (!row.get(c).isBlank()) {
                    continue;
                }
                CellOrigin origin = occupied.get(key(r, c));
                if (origin != null && origin.row < r && origin.row >= headerRows && !origin.text.isBlank()) {
                    row.set(c, origin.text);
                }
            }
        }
        return grid;
    }

    private int attrInt(String attrs, String name) {
        if (attrs == null || attrs.isBlank()) {
            return 1;
        }
        Matcher matcher = Pattern.compile(name + "\\s*=\\s*[\"']?(\\d+)", Pattern.CASE_INSENSITIVE)
                .matcher(attrs);
        return matcher.find() ? Integer.parseInt(matcher.group(1)) : 1;
    }

    private long key(int row, int col) {
        return ((long) row) * 10000 + col;
    }

    /** 一行里超过一半是非空且像数字 → 更像数据行，而不是表头 */
    private boolean looksLikeDataRow(List<String> row) {
        int nonEmpty = 0;
        int numeric = 0;
        for (String cell : row) {
            if (cell == null || cell.isBlank()) {
                continue;
            }
            nonEmpty++;
            if (NUMBER_PATTERN.matcher(cell.trim()).matches()) {
                numeric++;
            }
        }
        return nonEmpty > 0 && numeric * 2 >= nonEmpty;
    }

    private List<List<String>> parseRows(String tableHtml) {
        List<List<String>> rows = new ArrayList<>();
        Matcher rowMatcher = ROW_PATTERN.matcher(tableHtml);
        while (rowMatcher.find()) {
            List<String> cells = new ArrayList<>();
            Matcher cellMatcher = CELL_PATTERN.matcher(rowMatcher.group(1));
            while (cellMatcher.find()) {
                cells.add(cleanCell(cellMatcher.group(1)));
            }
            if (!cells.isEmpty()) {
                rows.add(cells);
            }
        }
        return rows;
    }

    /**
     * 单元格清洗：<br>/<p> 转换行，去标签，压空白。
     * 换行用"；"而不是空格，避免"1. 校准 2. 重启"被读成一步。
     */
    private String cleanCell(String raw) {
        if (raw == null) {
            return "";
        }
        String text = raw
                .replaceAll("(?i)<br\\s*/?>", "；")
                .replaceAll("(?i)</p>", "；")
                .replaceAll("&nbsp;", " ")
                .replaceAll("&amp;", "&")
                .replaceAll("&lt;", "<")
                .replaceAll("&gt;", ">");
        text = TAG_PATTERN.matcher(text).replaceAll("");
        text = text.replaceAll("；\\s*；", "；");
        text = text.replaceAll("\\s+", " ").trim();
        if (text.endsWith("；")) {
            text = text.substring(0, text.length() - 1);
        }
        return text;
    }

    private List<ContentElement> filterByType(List<ContentElement> elements, boolean table) {
        if (elements == null || elements.isEmpty()) {
            return List.of();
        }
        List<ContentElement> result = new ArrayList<>();
        for (ContentElement element : elements) {
            boolean match = table ? element.isTable() : element.isImage();
            if (match) {
                result.add(element);
            }
        }
        return result;
    }

    private ContentElement pick(List<ContentElement> list, int index) {
        return index < list.size() ? list.get(index) : null;
    }
}
