package know.engine.document.service;

import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class ElementSegmentBuilderTest {

    private final ElementSegmentBuilder builder = new ElementSegmentBuilder();

    @Test
    void expandsRowspanAndColspanIntoLayeredHeader() {
        String html = "<table>"
                + "<tr><th rowspan='2'>类别</th><th colspan='2'>指标</th><th colspan='2'>同比</th></tr>"
                + "<tr><th>本月</th><th>上月</th><th>本月</th><th>上月</th></tr>"
                + "<tr><td rowspan='2'>运行</td><td>90</td><td>88</td><td>+2.3%</td><td>-1.1%</td></tr>"
                + "<tr><td>91</td><td>89</td><td>+2.2%</td><td>-0.9%</td></tr>"
                + "<tr><td rowspan='2'>维护</td><td>12</td><td>15</td><td>-20.0%</td><td>+3.0%</td></tr>"
                + "<tr><td>13</td><td>16</td><td>-18.8%</td><td>+2.5%</td></tr>"
                + "</table>";

        ElementSegmentBuilder.Extraction extraction = builder.extract(html, List.of(), "测试文档");
        String text = extraction.elementSegments().values().iterator().next().text();

        assertTrue(text.contains("指标-本月：90"), text);
        assertTrue(text.contains("指标-上月：88"), text);
        assertTrue(text.contains("同比-本月：+2.3%"), text);
        assertTrue(text.contains("同比-上月：-1.1%"), text);
        assertTrue(text.contains("类别：运行"), text);
        assertTrue(text.contains("类别：维护"), text);
        assertFalse(text.contains("列4"), text);
        assertFalse(text.contains("列5"), text);
    }
}
