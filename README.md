# farmAI

> 实验室面向农业大模型的科研项目：构建农业领域知识问答系统，落地完整 RAG 能力，覆盖文档处理、文档存储、多轮问答、检索评测与回归验证。

## 项目概述

基于 Spring Boot + LangChain4j + Elasticsearch 的农业领域知识问答系统。

系统覆盖 PDF / Word / Markdown / Excel / CSV / TXT 多格式文档入库，提供文档解析、切分、混合检索、重排、流式生成、引用与评测能力。

## 核心亮点

### 1. 文档处理与存储

- 设计 **MinerU 解析 → MinIO 存储 → ES 索引** 的三段式入库流程；
- 支持 **6 种格式、5 种切分策略** 及表格逐行模式；
- 接入 MinerU `content_list`，获取表格 HTML、表注、页码等结构化信息；
- 表格处理：展开 `rowspan/colspan` 还原合并单元格，消费 MinerU 跨页合并结果并过滤空表，表格独立成块；
- 图片处理：Qwen-VL 生成“图注 / 版式 / 内容 / 图内文字”四段式描述，回填 md alt，进入文本索引；图注与页码由 `content_list` 绑定。

### 2. 多轮检索链路

- 意图识别：本地 Jev-Style 0.8B 判决模型（PyTorch/CUDA，读 yes/no logits，双问级联），低置信/超时/异常自动回退云端模型；
- 两阶段路由：阶段一判断是否需要检索，阶段二按 `related` 路由到 RAG 或通用问答；
- 查询改写：保留状态词与实体，补全多轮上下文；
- 检索：向量 **KNN + BM25** 双路召回；
- 融合：**RRF** 合并多路结果；
- 重排：本地 **BGE** 重排；
- 生成：**SSE** 流式输出，支持引用与图片注入。

优化效果：

- 意图识别延迟：**3.6 s → 80 ms**
- 意图识别准确率：**80.2% → 99.2%**

### 3. 数据一致性与幂等

- **Redis + MySQL** 双层会话记忆；
- 文档、版本、分段三表设计，按版本隔离切片；
- **AOP 分布式锁** 防止并发重复处理；
- 文件指纹去重，重复上传返回已有文档 ID；
- 异步向量化，定时任务补偿失败任务。

### 4. 检索评测与调优

- 搭建 **解析 / 检索 / 重排 / 生成** 四层评测；
- 解析层：TEDS / S-TEDS、表格检测、单元格准确率、跨页合并、图注保留与绑定；
- 检索层：Hit@5、MRR、Recall@5、NDCG@5；
- 重排层：Precision@1、NDCG@K；
- 生成层：RAGAS 口径 Context Precision / Recall、Faithfulness、Answer Correctness、Response Relevancy；
- 结合关键指标拆解错误样例；
- 通过多轮对比实验，分别验证重排阈值、单/双路召回、多路查询对 Hit@5 的增益；
- **Hit@5：80.8% → 99.2%**。

## 技术栈

- Java 21 / Spring Boot 3.5
- LangChain4j
- Elasticsearch（KNN + BM25）
- MySQL / Redis / MinIO
- MinerU（PDF 解析）
- Qwen-VL / Qwen 系列模型
- SSE（流式输出）

## 目录结构

```text
src/main/java/know/engine/
├── ai/            提示词、模型配置、AI 服务
├── chat/          问答、会话、SSE 流式输出
├── document/      文档上传、解析、切分、存储
├── eval/          检索 / 生成 / 上下文评测
├── rag/           检索、重排、注入、切片
└── common/        通用工具与基础设施

src/main/resources/
├── prompts/       提示词模板
├── static/        前端页面
└── eval/          评测数据集
```

## 快速开始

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

`application.yml` 已被 `.gitignore` 排除，不要提交真实配置。

配置环境变量：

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

### 4. Jev 本地意图服务（可选）

```bash
pip install -r scripts/requirements-jev.txt
python scripts/jev_service.py --host 127.0.0.1 --port 8010
```

模型目录默认：

```text
eval-data/jev/model/Jev-Style-0.8B-Decision-v3
```

可用 `JEV_MODEL_DIR` 覆盖，GPU 用 `JEV_DEVICE=cuda`。

Java 侧配置：

```yaml
jev:
  intent:
    enabled: true
    url: http://127.0.0.1:8010/decide
    timeout-ms: 800
    confidence-threshold: 0.6
```

行为：

- Jev 服务可用且置信度 ≥ 阈值 → 使用 Jev 结果；
- 超时 / 异常 / 低置信 → 自动回退 qwen `IntentRecognitionService`；
- Jev 服务没启动时，把 `enabled` 设为 `false`，不影响主链路。

阈值校准（130 条标注意图集，GPU 实测）：

| 阈值 | 覆盖率 | 接受样本准确率 | 回退率 |
|---|---|---|---|
| 0.6 | 96.9% | 99.21% | 3.1% |
| **0.7** | **93.1%** | **100%** | **6.9%** |
| 0.8 | 89.2% | 100% | 10.8% |

默认取 **0.7**：牺牲 3.8 个点覆盖率，换接受样本 0 错误；回退 qwen 的 6.9% 用例仍远低于全量调用 qwen 的延迟。

## 评测

- 解析层：离线脚本 `eval-data/evalkit/scripts/`（不在仓库内，按需从内部环境获取）；
- 检索 / 重排 / 生成层：Java eval 模块，入口 `/eval/run`；
- 支持 HTML 报告、CSV 明细、与上一轮对比、badcase 复核。

## 说明

- 仓库不包含业务 PDF、图片、模型权重、数据库 dump 和评测数据；
- 本地运行需要自行准备 MySQL / Redis / ES / MinIO / MinerU；
- 图片 alt 由 VLM 四段式描述生成，图内文字不是独立 OCR 结果。

## License

仅用于学习与技术交流。
