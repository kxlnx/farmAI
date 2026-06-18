package know.engine.rag.injector;

import com.alibaba.fastjson2.JSON;
import dev.langchain4j.data.message.ChatMessage;
import dev.langchain4j.data.message.ImageContent;
import dev.langchain4j.data.message.TextContent;
import dev.langchain4j.data.message.UserMessage;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.input.PromptTemplate;
import dev.langchain4j.rag.content.Content;
import dev.langchain4j.rag.content.injector.ContentInjector;
import dev.langchain4j.rag.content.injector.DefaultContentInjector;
import know.engine.document.service.FileStorageService;
import know.engine.rag.constant.MetadataKeyConstant;
import lombok.extern.slf4j.Slf4j;

import javax.imageio.ImageIO;
import javax.imageio.ImageReader;
import javax.imageio.stream.ImageInputStream;
import java.io.ByteArrayInputStream;
import java.io.InputStream;
import java.net.URI;
import java.util.ArrayList;
import java.util.Base64;
import java.util.Collections;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.regex.Pattern;

/**
 * 带图片的上下文注入器（v2）：
 *
 * - 文本照旧拼接（委托 DefaultContentInjector）；
 * - 命中图片块时，把图片从 MinIO 下载后转 Base64 传给多模态模型（不再把内网 URL 交给云端模型去拉）；
 * - 压缩取消（避免 ImageIO 质量/性能问题），改为准入：单图 token 预估超限 / 体积超限直接不带；
 * - OOM 防护：单请求顺序处理、单图字节上限、图片数上限、Base64 小缓存。
 */
@Slf4j
public class FigureAwareContentInjector implements ContentInjector {

    /** 是否需要图的启发式关键词；不命中则只给文本，省 token */
    private static final Pattern IMAGE_INTENT_PATTERN = Pattern.compile(
            "图|figure|fig\\.|趋势|颜色|布局|结构|横轴|纵轴|曲线|折线|柱状|截图|看图|影像|示意图|流程图",
            Pattern.CASE_INSENSITIVE);

    /** 单图体积上限：超过直接跳过，避免把内存打爆 */
    private static final int MAX_IMAGE_BYTES = 3 * 1024 * 1024;

    /** Base64 小缓存：按图片 URL 缓存结果，LRU 上限 40 条 */
    private static final int CACHE_MAX_ENTRIES = 40;

    private final DefaultContentInjector delegate;
    private final FileStorageService fileStorageService;
    private final int maxImages;
    private final int maxImageTokens;

    private final Map<String, CachedImage> imageCache = Collections.synchronizedMap(
            new LinkedHashMap<>(64, 0.75f, true) {
                @Override
                protected boolean removeEldestEntry(Map.Entry<String, CachedImage> eldest) {
                    return size() > CACHE_MAX_ENTRIES;
                }
            });

    public FigureAwareContentInjector(PromptTemplate promptTemplate,
                                      FileStorageService fileStorageService,
                                      int maxImages,
                                      int maxImageTokens) {
        this.delegate = new DefaultContentInjector(promptTemplate);
        this.fileStorageService = fileStorageService;
        this.maxImages = Math.max(0, maxImages);
        this.maxImageTokens = Math.max(200, maxImageTokens);
    }

    @Override
    public ChatMessage inject(List<Content> contents, ChatMessage chatMessage) {
        ChatMessage textMessage = delegate.inject(contents, chatMessage);
        if (!(chatMessage instanceof UserMessage) || !(textMessage instanceof UserMessage textUserMessage)) {
            return textMessage;
        }
        try {
            // 1. 只有用户真的问到图，才注入图片
            String userText = ((UserMessage) chatMessage).singleText();
            if (userText == null || !IMAGE_INTENT_PATTERN.matcher(userText).find()) {
                return textUserMessage;
            }
            List<FigureImage> figureImages = collectFigureImages(contents);
            if (figureImages.isEmpty() || maxImages == 0) {
                return textUserMessage;
            }

            String text = textUserMessage.singleText();
            if (text == null || text.isBlank()) {
                return textUserMessage;
            }

            // 2. 逐张下载 + Base64 + token 准入（顺序处理，避免并发 OOM）
            //    每张图前插入“文档/图号/图注”标签，模型才能把图与问题对上
            List<dev.langchain4j.data.message.Content> messageContents = new ArrayList<>();
            messageContents.add(new TextContent(text));
            messageContents.add(new TextContent("\n\n下面是与问题相关的原图（按标签对应）："));
            int usedTokens = 0;
            int addedImages = 0;
            for (FigureImage figureImage : figureImages) {
                if (addedImages >= maxImages) {
                    break;
                }
                CachedImage image = loadImage(figureImage.imageUrl());
                if (image == null) {
                    continue;
                }
                if (usedTokens + image.tokens() > maxImageTokens) {
                    log.info("图片 token 超预算，跳过: url={}, tokens={}",
                            figureImage.imageUrl(), image.tokens());
                    continue;
                }
                usedTokens += image.tokens();
                messageContents.add(new TextContent("\n" + imageLabel(figureImage)));
                messageContents.add(new ImageContent(image.base64(), image.mimeType()));
                addedImages++;
            }
            if (addedImages == 0) {
                return textUserMessage;
            }
            log.info("本轮注入图片 {} 张，预估图片 token={}", addedImages, usedTokens);
            return UserMessage.from(messageContents);
        } catch (Exception e) {
            // 图片注入失败不影响文本回答
            log.warn("图片注入失败，退回纯文本: {}", e.getMessage());
            return textUserMessage;
        }
    }

    /**
     * 从命中片段里收集图片 + 身份（figureId/文档标题/图注）：
     * 优先 imageUrls（JSON 数组），兼容老的 imageUrl；按 URL 去重。
     */
    private List<FigureImage> collectFigureImages(List<Content> contents) {
        Set<String> seenUrls = new LinkedHashSet<>();
        List<FigureImage> images = new ArrayList<>();
        if (contents == null) {
            return images;
        }
        for (Content content : contents) {
            TextSegment segment = content.textSegment();
            if (segment == null || segment.metadata() == null) {
                continue;
            }
            if (!MetadataKeyConstant.BLOCK_TYPE_FIGURE.equals(
                    segment.metadata().getString(MetadataKeyConstant.BLOCK_TYPE))) {
                continue;
            }
            String figureId = segment.metadata().getString(MetadataKeyConstant.FIGURE_ID);
            String documentTitle = segment.metadata().getString(MetadataKeyConstant.FILE_NAME);
            String caption = segment.metadata().getString(MetadataKeyConstant.CAPTION);
            List<String> urls = new ArrayList<>();
            String urlsJson = segment.metadata().getString(MetadataKeyConstant.IMAGE_URLS);
            if (urlsJson != null && !urlsJson.isBlank()) {
                try {
                    List<String> parsed = JSON.parseArray(urlsJson, String.class);
                    if (parsed != null) {
                        urls.addAll(parsed);
                    }
                } catch (Exception ignored) {
                    // 解析失败退回单 URL
                }
            }
            String singleUrl = segment.metadata().getString(MetadataKeyConstant.IMAGE_URL);
            if (singleUrl != null && !singleUrl.isBlank()) {
                urls.add(singleUrl);
            }
            for (String url : urls) {
                if (url == null || url.isBlank() || !seenUrls.add(url.trim())) {
                    continue;
                }
                images.add(new FigureImage(figureId, documentTitle, caption, url.trim()));
                if (images.size() >= maxImages * 2) {
                    return images;
                }
            }
        }
        return images;
    }

    /**
     * 图片标签：文档《X》图3 原图｜图注（截断），用于让模型把图和文本对上。
     */
    private String imageLabel(FigureImage image) {
        StringBuilder label = new StringBuilder("【");
        if (image.documentTitle() != null && !image.documentTitle().isBlank()) {
            label.append("文档《").append(image.documentTitle().trim()).append("》");
        }
        label.append(figureNumber(image.figureId())).append(" 原图");
        if (image.caption() != null && !image.caption().isBlank()) {
            String caption = image.caption().trim();
            if (caption.length() > 80) {
                caption = caption.substring(0, 80);
            }
            label.append("｜").append(caption);
        }
        return label.append("】").toString();
    }

    /**
     * fig-3 / 12:34:fig-3 → 图3
     */
    private String figureNumber(String figureId) {
        if (figureId == null || figureId.isBlank()) {
            return "图片";
        }
        String last = figureId.substring(figureId.lastIndexOf(':') + 1);
        if (last.startsWith("fig-")) {
            return "图" + last.substring(4);
        }
        return last;
    }

    private record FigureImage(String figureId, String documentTitle, String caption, String imageUrl) {
    }

    /**
     * 从 MinIO 下载图片并转 Base64；带体积/尺寸准入。
     * 不做压缩，避免 ImageIO 的 JPEG 质量与 CPU 开销。
     */
    private CachedImage loadImage(String imageUrl) {
        CachedImage cached = imageCache.get(imageUrl);
        if (cached != null) {
            return cached;
        }
        try {
            String objectName = toObjectName(imageUrl);
            if (objectName == null) {
                return null;
            }
            byte[] bytes;
            try (InputStream stream = fileStorageService.downloadFile(objectName)) {
                bytes = stream.readAllBytes();
            }
            if (bytes == null || bytes.length == 0 || bytes.length > MAX_IMAGE_BYTES) {
                log.warn("图片体积不合法/过大，跳过: url={}, bytes={}", imageUrl, bytes == null ? 0 : bytes.length);
                return null;
            }
            String mimeType = detectMimeType(objectName);
            int tokens = estimateImageTokens(bytes);
            if (tokens > maxImageTokens) {
                log.info("单图 token 超限，跳过: url={}, tokens={}", imageUrl, tokens);
                return null;
            }
            CachedImage image = new CachedImage(Base64.getEncoder().encodeToString(bytes), mimeType, tokens);
            imageCache.put(imageUrl, image);
            return image;
        } catch (Exception e) {
            log.warn("图片下载/编码失败，跳过: url={}, error={}", imageUrl, e.getMessage());
            return null;
        }
    }

    /**
     * http://host:9090/bucket/converted/xxx/images/a.jpg → converted/xxx/images/a.jpg
     */
    private String toObjectName(String imageUrl) {
        try {
            String path = URI.create(imageUrl).getPath();
            if (path == null || path.length() <= 1) {
                return null;
            }
            String objectName = path.substring(1);
            int slash = objectName.indexOf('/');
            return slash > 0 ? objectName.substring(slash + 1) : objectName;
        } catch (Exception e) {
            return null;
        }
    }

    private String detectMimeType(String objectName) {
        String lower = objectName.toLowerCase();
        if (lower.endsWith(".png")) return "image/png";
        if (lower.endsWith(".gif")) return "image/gif";
        if (lower.endsWith(".webp")) return "image/webp";
        if (lower.endsWith(".bmp")) return "image/bmp";
        return "image/jpeg";
    }

    /**
     * 图片 token 预估：Qwen/OpenAI 视觉通用 patch 算法，28px 一格。
     */
    private int estimateImageTokens(byte[] bytes) {
        try (ImageInputStream input = ImageIO.createImageInputStream(new ByteArrayInputStream(bytes))) {
            if (input == null) {
                return Integer.MAX_VALUE;
            }
            Iterator<ImageReader> readers = ImageIO.getImageReaders(input);
            if (!readers.hasNext()) {
                return Integer.MAX_VALUE;
            }
            ImageReader reader = readers.next();
            try {
                reader.setInput(input, true, true);
                int width = reader.getWidth(0);
                int height = reader.getHeight(0);
                int patches = (int) Math.ceil(width / 28.0) * (int) Math.ceil(height / 28.0);
                return Math.max(1, patches);
            } finally {
                reader.dispose();
            }
        } catch (Exception e) {
            return Integer.MAX_VALUE;
        }
    }

    private record CachedImage(String base64, String mimeType, int tokens) {
    }
}
