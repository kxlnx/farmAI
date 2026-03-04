# farmAI

农业园区知识问答系统（RAG Knowledge Engine）。

基于 Spring Boot + LangChain4j + Elasticsearch 的文档问答服务，覆盖 PDF / Word / Markdown / Excel 解析、切分、混合检索、重排、流式生成与引用。

## 功能

- 多格式文档入库：PDF、Word、Markdown、Excel、CSV、TXT
- 文档解析：MinerU 解析 PDF/Word，表格、图片、图注、content_list 结构化信息
- 表格处理：跨页合并结果消费、空表过滤、表格独立成块、键值化文本
- 图片处理：Qwen-VL 生成“图注/版式/内容/图内文字”四段式描述，回填 md alt 并进入文本索引
- 检索链路：ES 向量 KNN + BM25 双路召回 → RRF 融合 → BGE 重排
- 生成：SSE 流式输出，支持图片意图命中时注入原图
- 评测：解析层（TEDS/S-TEDS、表格检测、单元格、跨页合并、图注）、检索层（Hit@K/MRR/Recall@K/NDCG@K）、重排层（Precision@1/NDCG）、生成层（RAGAS 口径指标）

## 技术栈

- Java 21 / Spring Boot 3.5
- LangChain4j
- Elasticsearch（KNN + BM25）
- MySQL / Redis / MinIO
- MinerU（PDF 解析）
- Qwen-VL / Qwen 系列模型

## 启动

### 1. 环境

- JDK 21
- Maven 3.9+
- MySQL 8
- Redis
- Elasticsearch 8
- MinIO
- MinerU API（默认 `http://localhost:8000`）

### 2. 配置

```bash
cp src/main/resources/application.example.yml src/main/resources/application.yml
```

不要提交 `application.yml`，它已被 `.gitignore` 排除。

配置以下环境变量，或直接在本地 `application.yml` 中填写：

```bash
DB_PASSWORD=your-mysql-password
DASHSCOPE_API_KEY=your-dashscope-api-key
MINIO_ACCESS_KEY=your-minio-access-key
MINIO_SECRET_KEY=your-minio-secret-key
DRUID_LOGIN_PASSWORD=your-druid-password
```

### 3. 运行

```bash
mvn spring-boot:run
```

默认端口：`8009`。

## 目录

```text
src/main/java/know/engine/        后端代码
src/main/resources/prompts/       提示词
src/main/resources/static/        前端页面
eval-data/evalkit/scripts/        离线解析评测脚本（不入库）
```

## 说明

- 仓库不包含业务 PDF、图片、模型权重、数据库 dump 和评测数据；
- 本地运行需要自行准备 MySQL / Redis / ES / MinIO / MinerU；
- 评测数据与模型文件体积较大，建议按需从内部环境获取。

## License

仅用于学习与技术交流。
