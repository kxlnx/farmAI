package know.engine.rag.recheck;

import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * 补救检索的关键词抽取器（规则版，零 token 成本）。
 *
 * <p>规则：
 * <ol>
 *   <li>抽取编号 / 型号 / 英文词 / 数字：{@code HG-220}、{@code E-17}、{@code 30}、{@code Aurora-7}</li>
 *   <li>按标点切分成中文片段，长度 2~16 的片段作为关键词（中文分词交给 ES analyzer，不在 Java 里另切）</li>
 *   <li>关键词命中不足 3 个时，追加整句作为兜底词，避免纯中文长句抽不出词</li>
 * </ol>
 * 最多返回 {@link #MAX_KEYWORDS} 个，保持出现顺序。</p>
 */
public final class RecheckKeywordExtractor {

    /** 单次补救最多使用的关键词数：够覆盖实体与主题，又不至于把 bool.should 撑爆 */
    private static final int MAX_KEYWORDS = 6;

    /** 编号 / 型号 / 英文词 / 数字 */
    private static final Pattern ALNUM = Pattern.compile("[A-Za-z][A-Za-z0-9._-]{0,31}|\\d{2,}");

    /** 中文片段（交给 ES analyzer 再分词） */
    private static final Pattern CJK_CHUNK = Pattern.compile("[\\u4e00-\\u9fff]{2,16}");

    /** 标点与空白分隔符 */
    private static final Pattern DELIMITER =
            Pattern.compile("[\\s\\p{Punct}，。！？；：、（）()【】《》〈〉“”‘’·—…/\\\\]+");

    /** 停用片段：不作为独立关键词 */
    private static final Set<String> STOP_WORDS = Set.of(
            "什么", "怎么", "为什么", "如何", "哪些", "这个", "那个", "一下",
            "可以", "是否", "有没有", "的话", "还是", "就是", "现在",
            "我们", "你们", "他们", "请问", "麻烦", "告诉"
    );

    private RecheckKeywordExtractor() {
    }

    /**
     * 抽取补救检索关键词。
     *
     * @param question 原始问题 / 上一轮问题 + 当前句
     * @return 关键词列表；入参为空时返回空列表
     */
    public static List<String> extract(String question) {
        if (question == null || question.isBlank()) {
            return List.of();
        }
        Set<String> keywords = new LinkedHashSet<>();

        // 1. 编号、型号、英文词、数字，优先级最高
        Matcher alnum = ALNUM.matcher(question);
        while (alnum.find() && keywords.size() < MAX_KEYWORDS) {
            keywords.add(alnum.group());
        }

        // 2. 按标点切分，中文片段交给 ES analyzer
        for (String part : DELIMITER.split(question)) {
            if (keywords.size() >= MAX_KEYWORDS) {
                break;
            }
            if (part == null || part.isBlank()) {
                continue;
            }
            Matcher cjk = CJK_CHUNK.matcher(part);
            while (cjk.find() && keywords.size() < MAX_KEYWORDS) {
                String candidate = cjk.group();
                if (!STOP_WORDS.contains(candidate)) {
                    keywords.add(candidate);
                }
            }
        }

        // 3. 关键词太少时追加整句兜底：ES match 会把整句分词成多个词
        if (keywords.size() < 3 && question.length() <= 80) {
            keywords.add(question.trim());
        }

        return new ArrayList<>(keywords);
    }
}
