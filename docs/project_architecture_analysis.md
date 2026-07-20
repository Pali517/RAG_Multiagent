# RAG Multiagent 项目背景与代码架构分析

## 1. 项目定位

本项目是一个面向云服务商客服场景的 RAG + 多 Agent 智能问答系统。它的核心目标不是做一个通用聊天机器人，而是围绕云服务器、GPU 选型、产品规格、价格计费、故障排查、最佳实践等知识域，提供可追溯、可校验、可观测的问答服务。

项目同时保留了通用问答和多模态识图能力：当问题被识别为 `general` 或 `chitchat` 时，不进入知识库检索，而是直接调用轻量 LLM 生成回答；当请求携带图片时，进入 `vision` 图片理解节点；当问题属于云服务业务域时，进入 RAG 检索和多 Agent 编排流程。

## 2. 业务背景

传统客服知识问答常见问题包括：

- 文档多、更新快，人工客服检索成本高。
- 云产品型号、SKU、GPU 规格、计费规则等信息精确度要求高。
- 纯 LLM 容易编造价格、配置、命令或过期信息。
- 用户问题往往多轮、带指代，例如“它多少钱”“这个适合训练吗”。
- 生产环境需要限流、会话、监控、健康检查和可扩展部署。

本项目的设计重点是把 LLM 作为编排、生成和质检能力，把事实来源放在知识库和检索结果中，尽量降低幻觉风险。

## 3. 技术栈概览

| 层级 | 技术/组件 | 作用 |
|---|---|---|
| API 服务 | FastAPI / Uvicorn | 提供聊天、知识库管理、摄取、健康检查、指标接口 |
| Agent 编排 | LangGraph | Router、Retriever、Expert、Answer、Verifier 多节点流程 |
| LLM 接入 | OpenAI 兼容协议 + DashScope | 通义千问 qwen-turbo/plus/max 与 qwen-vl-plus 调用 |
| Embedding | text-embedding-v3 | 文档和查询向量化 |
| Rerank | DashScope gte-rerank-v2 | 对融合检索结果重排 |
| 向量库 | Milvus 2.4 | 存储 chunk 向量和元数据 |
| 关键词检索 | jieba + rank-bm25 | 弥补 SKU、型号等精确匹配问题 |
| 会话/限流 | Redis | 多轮历史、固定窗口限流 |
| 可观测性 | structlog + prometheus-client | JSON 日志、延时、token、检索空命中等指标 |
| 部署 | Docker Compose | API、Redis、Milvus、Prometheus 编排 |

## 4. 总体架构

```mermaid
flowchart TD
    U["用户/前端"] --> A["FastAPI /api/v1/chat"]
    A --> R["读取 Redis 会话历史"]
    R --> G["LangGraph agent_graph"]
    G --> Router["RouterAgent: 意图识别 + 查询改写"]
    Router -->|vision| Vision["VisionAgent: 图片理解/图文问答"]
    Router -->|general/chitchat| General["通用 LLM 回答"]
    Router -->|业务问题| Retriever["RetrieverAgent: 混合检索"]
    Retriever -->|无命中且像业务问题| Fallback["业务兜底回答"]
    Retriever -->|无命中且不像业务问题| General
    Retriever -->|有命中| Expert["ExpertAgent: 领域分析"]
    Expert --> Answer["AnswerAgent: 带引用生成"]
    Answer --> Verifier["VerifierAgent: 事实一致性校验"]
    Verifier -->|未通过且未达上限| Answer
    Verifier -->|通过或达上限| Done["返回答案"]
    Vision --> Done
    General --> Done
    Fallback --> Done
    Done --> W["写回 Redis 会话历史"]
```

## 5. 请求处理链路

入口文件是 `app/main.py`。

### 5.1 服务启动

FastAPI 使用 lifespan 初始化：

1. 初始化结构化日志。
2. 调用 `vector_store.ensure_collection()`，确保 Milvus 集合存在。
3. 调用 `bm25_index.rebuild()`，从 Milvus 拉取文本重建内存 BM25 索引。
4. 初始化失败不会阻塞启动，具体依赖状态通过 `/readyz` 暴露。

### 5.2 聊天接口

`POST /api/v1/chat` 的流程：

1. 通过 `rate_limit` 做 Redis 固定窗口限流。
2. 根据 `session_id` 从 Redis 读取最近多轮历史。
3. 调用 `agent_graph.ainvoke()` 执行 LangGraph。
4. 记录请求耗时、意图、状态指标。
5. 将用户问题和助手回答追加回 Redis 会话。
6. 返回 `answer`、`intent`、`model`、`citations`、`verified`、`latency_ms`。

请求可选传入 `response_model`，支持 `qwen-turbo`、`qwen-plus`、`qwen-max`。该字段用于通用问答和 RAG 最终生成；视觉请求仍使用 `qwen-vl-plus`。

## 6. Agent 编排设计

相关文件：

- `app/agents/state.py`
- `app/agents/graph.py`
- `app/agents/nodes.py`

### 6.1 状态模型

`AgentState` 是贯穿全流程的共享状态，包含：

- 用户输入：`query`、`history`、`session_id`、`image_data_url`
- 路由结果：`intent`、`rewritten_query`
- 检索结果：`documents`
- 领域分析：`expert_analysis`
- 生成结果：`answer`、`citations`
- 校验结果：`verified`、`verify_feedback`、`regenerate_count`

### 6.2 意图分类

当前意图包括：

| Intent | 用途 |
|---|---|
| `product_spec` | 产品规格查询 |
| `pricing` | 定价、计费、账单问题 |
| `gpu_selection` | GPU 选型推荐 |
| `troubleshooting` | 故障排查 |
| `best_practice` | 架构建议、最佳实践 |
| `vision` | 图片理解、图文问答 |
| `general` | 通用知识问答、写作、翻译、编程、生活常识 |
| `chitchat` | 问候、寒暄、闲聊 |

`vision` 会进入多模态视觉模型节点；`general` 和 `chitchat` 会直接进入通用 LLM 回答节点，不走知识库检索。

### 6.3 业务关键词保险

`nodes.py` 中的 `_looks_like_business_question()` 是一层代码级兜底，用于修正路由模型误判：

- 如果模型把“牛顿是谁？”误判为 `best_practice`，代码会检查它不像云服务业务问题，然后强制改为 `general`。
- 如果问题误入检索并且无命中，`fallback_node()` 也会再次检查；非业务问题会转去通用 LLM，而不是返回知识库无资料话术。

这解决了通用问题被错误送入 RAG 后返回“当前知识库中没有找到资料”的问题。

### 6.4 生成与校验回环

业务问题流程为：

```text
router -> retriever -> expert -> generate -> verifier
```

如果 `verifier` 认为答案未通过，且重试次数小于 `MAX_REGENERATE=2`，会带着反馈回到 `generate` 节点重新生成。这样可以减少事实不一致和引用不充分的问题。

## 7. RAG 数据链路

### 7.1 知识摄取

入口：

- API: `POST /api/v1/ingest`
- 知识库页一键入库: `POST /api/v1/kb/ingest`
- 单篇手动入库: `POST /api/v1/kb/documents/{doc_id}/ingest`
- CLI: `python -m scripts.run_ingest data/knowledge_base`

核心文件：`app/rag/ingest.py`

流程：

1. 扫描知识库目录下的 Markdown 文件。
2. 用 `python-frontmatter` 读取 frontmatter，提取 `category`。
3. 调用 `chunk_markdown()` 分块。
4. 查询 Milvus 中已有的 `chunk_hash`，跳过未变更 chunk。
5. 对新增 chunk 调用 embedding API。
6. upsert 到 Milvus。
7. 删除同一文档中已不存在的旧 chunk。
8. 重建内存 BM25 索引。

### 7.2 知识库管理

参考 `zhanghang2017/AI-chat-rag` 的“上传、手动派发入库、出库、查看分段”工作流，本项目新增了同类的轻量管理层，并直接复用现有 FastAPI 与 RAG 摄取管道。

核心文件：

- `app/rag/kb_manager.py`
- `app/rag/ingest.py`
- `app/rag/vector_store.py`
- `app/static/index.html`

能力包括：

- 保存手动录入文本或浏览器读取的 `.md/.txt` 文件到 `data/knowledge_base`。
- 自动写入 frontmatter：`title`、`category`、`updated_at`。
- 读取已有文档内容并在前端重新编辑。
- 预览 `chunk_markdown()` 的实际分段结果，便于入库前检查标题路径和内容粒度。
- 单篇文档手动入库，避免每次都扫描整个目录。
- 文档出库：按 `doc_id` 删除 Milvus 中对应 chunk，源文件保留。
- 删除文档：先删除向量，再删除源 Markdown 文件。
- 入库或出库后重建进程内 BM25 索引。

### 7.3 Markdown 分块

核心文件：`app/rag/chunking.py`

设计点：

- 按 Markdown 标题层级切分。
- 将标题路径注入正文，例如 `【GPU 选型指南 > A100 vs H100】`。
- 超长段落按 token 数切分，保留 overlap。
- `chunk_hash = sha256(doc_id|text)[:16]`，用于增量摄取。

### 7.4 Milvus 存储结构

核心文件：`app/rag/vector_store.py`

集合字段：

| 字段 | 类型 | 作用 |
|---|---|---|
| `chunk_hash` | VARCHAR 主键 | 幂等 upsert、去重 |
| `doc_id` | VARCHAR | 来源文档 |
| `category` | VARCHAR | 领域分类过滤 |
| `title_path` | VARCHAR | 引用溯源展示 |
| `text` | VARCHAR | 原文 chunk |
| `vector` | FLOAT_VECTOR | embedding 向量 |
| `updated_at` | INT64 | 摄取时间戳 |

索引使用 HNSW + COSINE，适合中型规模向量检索。

### 7.5 混合检索

核心文件：`app/rag/retriever.py`

检索流程：

1. 查询文本调用 embedding。
2. 并发执行：
   - Milvus 向量检索
   - BM25 关键词检索
3. 使用 RRF 融合两路结果。
4. 调用 DashScope rerank 模型重排。
5. 根据 `min_relevance_score` 过滤低相关结果。

这个设计兼顾：

- 语义召回：适合自然语言问题。
- 精确匹配：适合 A100、H100、ecs.g8i、价格表等 SKU/型号问题。
- 防幻觉：低相关结果不进入生成上下文。

## 8. LLM 封装

核心文件：`app/llm.py`

封装了三类能力：

| 函数 | 作用 |
|---|---|
| `chat()` | 非流式 LLM 对话，支持 JSON mode，记录 token 指标 |
| `chat_multimodal()` | 多模态图文问答，支持 text + image_url content parts |
| `chat_stream()` | 流式对话，目前预留，主接口未使用 |
| `embed()` | 批量 embedding，按 10 条自动分批 |
| `rerank()` | DashScope TextReRank，同步 SDK，由调用方放入线程池 |

可靠性策略：

- OpenAI 客户端自身重试关闭，统一交给 tenacity。
- `chat()` 和 `embed()` 使用指数退避重试。
- `rerank()` 失败时降级为原始顺序和中性分数，不阻断主流程。

## 9. 会话、限流与可观测性

### 9.1 会话记忆

核心文件：`app/memory.py`

- Redis key: `session:{session_id}:history`
- 保留最近 `max_history_turns * 2` 条消息。
- Redis 不可用时降级为空历史，写入失败也不阻断问答。

### 9.2 限流

核心文件：`app/ratelimit.py`

- 固定窗口计数。
- 调用方优先使用 `x-api-key`，否则使用客户端 IP。
- Redis 故障时 fail-open，优先保证可用性。

### 9.3 指标与日志

核心文件：`app/observability.py`

指标包括：

| 指标 | 含义 |
|---|---|
| `rag_requests_total` | 请求总数，按 intent/status 区分 |
| `rag_request_latency_seconds` | 端到端延时 |
| `rag_stage_latency_seconds` | router/retrieve/rerank/expert/answer/verify 等阶段延时 |
| `rag_llm_tokens_total` | LLM token 消耗 |
| `rag_retrieval_empty_total` | 检索无命中次数 |
| `rag_active_sessions` | 活跃会话数 |

日志使用 structlog 输出 JSON，便于后续接入 ELK、Loki 或云日志服务。

## 10. API 与前端

### 10.1 API

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/` | 返回静态聊天页面 |
| `POST` | `/api/v1/chat` | 多轮问答，支持可选 `image_data_url` 图片识别 |
| `POST` | `/api/v1/ingest` | 触发知识库摄取 |
| `POST` | `/api/v1/kb/ingest` | 知识库页面一键入库 |
| `GET` | `/api/v1/kb/documents` | 列出知识库文档和入库状态 |
| `POST` | `/api/v1/kb/documents` | 保存手动文档，可选立即入库 |
| `GET` | `/api/v1/kb/documents/{doc_id}` | 读取单篇文档内容，用于编辑 |
| `POST` | `/api/v1/kb/documents/{doc_id}/ingest` | 单篇文档手动入库 |
| `POST` | `/api/v1/kb/documents/{doc_id}/out` | 单篇文档出库，仅删除向量 |
| `GET` | `/api/v1/kb/documents/{doc_id}/chunks` | 预览文档 chunk 分段 |
| `DELETE` | `/api/v1/kb/documents/{doc_id}` | 删除源文件并同步删除向量 |
| `DELETE` | `/api/v1/session/{id}` | 清空会话 |
| `GET` | `/healthz` | 进程存活 |
| `GET` | `/readyz` | Redis/Milvus 就绪检查 |
| `GET` | `/metrics` | Prometheus 指标 |

### 10.2 前端页面

前端是单文件静态页面：`app/static/index.html`。

能力包括：

- 会话 ID 保存在 localStorage。
- 聊天消息渲染。
- 图片上传、预览、删除和图文一起发送。
- 文本回答模型选择：快速、均衡、高质量。
- 聊天/知识库双工作区切换。
- 知识库页支持手动录入、读取本地 `.md/.txt`、编辑已有文档、保存并入库、单篇入库、一键入库、出库、删除和 chunk 预览。
- 简易 Markdown 渲染。
- 意图、verified、latency 等元信息展示。
- citations 折叠展示。
- 健康状态检测和新会话按钮。

## 11. 部署结构

`docker-compose.yml` 定义：

- `api`: FastAPI 服务
- `redis`: 会话和限流
- `etcd`: Milvus 依赖
- `minio`: Milvus 对象存储依赖
- `milvus`: standalone 向量库
- `prometheus`: 指标采集

生产部署关注点：

- API 服务本身无状态，可横向扩容。
- Redis 是会话和限流共享状态。
- BM25 当前为进程内内存索引，多副本部署时每个副本各自重建。
- Milvus 是核心持久化知识库。

## 12. 测试与评估

### 12.1 单元测试

文件：`tests/test_core.py`

覆盖内容：

- Markdown 分块和标题路径保留。
- chunk hash 稳定性。
- 长文本二次分块。
- RRF 融合去重和共同命中加权。
- LangGraph 分支逻辑。
- 通用问题直连 LLM。
- 路由误判修正。
- fallback 对非业务问题转通用 LLM。
- 知识库文件名清洗、路径穿越拦截、保存与分段预览。

### 12.2 离线评估

文件：`scripts/evaluate.py`

评估集：`data/eval/golden_qa.json`

指标：

- 检索 hit@5
- 关键词覆盖率
- LLM 裁判 1-5 分

评估依赖 Milvus、知识库数据和 LLM API Key。

## 13. 当前代码中的重要修复与兼容处理

### 13.1 LangChain debug 兼容

`app/__init__.py` 对 `langchain_core.globals.get_debug` 做了安全包装，避免某些依赖组合下出现：

```text
AttributeError: module 'langchain' has no attribute 'debug'
```

这是 LangChain 包拆分和兼容旧根模块逻辑导致的问题。

### 13.2 pymilvus 间接依赖约束

`requirements.txt` 中增加：

```text
setuptools>=69,<81
marshmallow<4
```

原因：

- `pymilvus==2.4.9` 仍依赖 `pkg_resources`。
- `environs<=9.5.0` 与 `marshmallow 4.x` 不兼容。

### 13.3 通用问题误入 RAG 的修复

新增 `general` 意图，并在路由和 fallback 层加双重保险，避免非业务问题因误判进入知识库检索后返回“当前知识库中没有找到资料”。

## 14. 架构优点

1. **业务链路清晰**
   通用问题和业务问题分流，业务问题再进入 RAG + 多 Agent 流程。

2. **检索鲁棒性较好**
   向量检索 + BM25 + RRF + rerank，对 SKU 和自然语言问题都更友好。

3. **防幻觉设计完整**
   相关度阈值、无命中兜底、引用标注、Verifier 回环共同降低幻觉风险。

4. **增量摄取节省成本**
   chunk_hash 避免重复 embedding，delete_stale 保证文档更新后旧 chunk 被清理。

5. **生产意识较强**
   具备限流、会话、健康检查、Prometheus 指标、Docker Compose 编排。

## 15. 主要风险与改进建议

### 15.1 数据新鲜度

当前 Milvus 有 `updated_at` 字段，但回答生成阶段没有显式使用它。

建议：

- 将 `updated_at` 带入 `RetrievedDoc`。
- 在引用中返回更新时间。
- 对价格、库存、优惠、最新配置等高时效问题增加 freshness guard。
- 高时效数据优先查实时业务 API，而不是只依赖知识库。

### 15.2 BM25 内存索引扩展性

当前 BM25 在每个 API 进程内维护，适合中小规模。

风险：

- 多 worker/多副本时索引各自加载，占用内存。
- 摄取后需要各副本同步刷新，否则短时间内索引不一致。
- 文档超过 10 万 chunk 后建议迁移到 Elasticsearch/OpenSearch。

### 15.3 摄取接口安全

`POST /api/v1/ingest` 和 `/api/v1/kb/*` 管理接口当前没有鉴权。

建议：

- 仅内网开放。
- 增加 admin token。
- 加摄取任务队列，避免 API 请求长时间阻塞。

### 15.4 通用问题和业务问题边界

目前有 LLM 路由 + 关键词兜底，已经可用，但关键词规则仍可能漏判。

建议：

- 把业务关键词提到配置文件。
- 记录路由误判样本。
- 定期用评估集回归路由效果。

### 15.5 流式响应未接入

`chat_stream()` 已实现，但 `/api/v1/chat` 使用非流式。

建议：

- 新增 `/api/v1/chat/stream`。
- 前端用 SSE 或 Fetch stream 渲染。
- 可显著降低首字延迟。

### 15.6 API 容器构建依赖外网

Dockerfile 直接从 Docker Hub 拉 `python:3.11-slim`，网络受限环境可能失败。

建议：

- 使用公司内网镜像源。
- 固定基础镜像 digest。
- pip 配置国内/私有 PyPI 镜像。

## 16. 推荐演进路线

### 短期

- 强制使用新端口或清理旧 uvicorn 进程，避免测试访问旧代码。
- 给 `/api/v1/ingest` 加简单鉴权。
- 将 `updated_at` 返回到 citations。
- 增加更多路由测试样例。

### 中期

- 接入实时价格/库存/公告 API。
- 增加 freshness guard。
- 增加流式回答接口。
- 将业务关键词、意图配置外置。

### 长期

- BM25 迁移到 Elasticsearch/OpenSearch。
- 摄取改为异步任务队列。
- 建立自动评估流水线。
- 加入用户反馈闭环，沉淀低置信和失败样本。

## 17. 结论

这个项目已经具备一个中型 RAG 智能客服系统的主要骨架：FastAPI 服务层、LangGraph 多 Agent 编排、Milvus 向量库、BM25 精确检索、rerank、防幻觉校验、Redis 会话限流、Prometheus 可观测性和 Docker Compose 部署。

当前最值得继续增强的方向是数据新鲜度、摄取安全、实时业务 API 接入和检索系统扩展性。只要补齐这些环节，它可以从课程/演示项目进一步演进为可落地的企业客服知识问答平台。
