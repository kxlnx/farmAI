package know.engine.document.entity;

import java.util.List;

/**
 * MinerU content_list.json 中的一个元素。
 *
 * 只保留切分需要的字段：
 * - type：text / image / table / equation
 * - caption：图注或表注（原字段 img_caption / table_caption，通常为数组，这里拼成一段）
 * - imgPath：type=image 时的图片相对路径，例如 images/p1-3.jpg
 * - tableBody：type=table 时 MinerU 输出的 HTML
 * - pageIdx / bbox：页码与坐标，用于引用回溯
 *
 * 不解析字段：footnote、block 嵌套等，v1 用不到。
 */
public record ContentElement(
        String type,
        String text,
        String caption,
        String imgPath,
        String tableBody,
        Integer pageIdx,
        List<Integer> bbox
) {

    public boolean isImage() {
        return "image".equals(type);
    }

    public boolean isTable() {
        return "table".equals(type);
    }
}