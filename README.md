# RAG+ 多 Agent 智能客服平台

面向云服务商的工业级 RAG + 多 Agent 智能问答平台，覆盖产品规格、定价、GPU 选型、故障排查与最佳实践知识域。目标规模：日活 5k、峰值并发 200。

## 项目特性

- **多 Agent 编排**：LangGraph 驱动的 Router → Retriever → Expert → Answer → Verifier 流水线
- **混合检索**：Milvus 向量检索 + BM25 关键词检索 → RRF 融合 → gte-rerank-v2 重排
- **防幻觉设计**：相关度阈值过滤 + 无命中兜底 + Verifier 事实校验回环 + 引用 [n] 标注
- **多模态支持**：图片理解/图文问答走 qwen-vl-plus 视觉模型
- **成本可控**：模型分层（turbo/plus/max），token 消耗 Prometheus 打点
- **知识库管理**：Web 前端支持手动录入、编辑、入库、出库、chunk 预览
- **生产就绪**：Redis 会话记忆 + 限流 + Prometheus 可观测 + Docker Compose 一键部署

## 架构总览

```
                       ┌────────────────────────────────────────────┐
 用户 ──► FastAPI ────►│              LangGraph 多 Agent 编排         │
        (限流/会话)     │                                            │
                       │  Router(qwen-turbo)                        │
                       │    ├─ vision ────► 图片理解/图文问答         │
                       │    ├─ chitchat ──► 通用问题轻量直答          │
                       │    └─ Retriever ──┬─ 无命中 ──► Fallback    │
                       │                   └─ Expert(qwen-plus)     │
                       │                        │                   │
                       │                     Answer(qwen-max)◄──┐   │
                       │                        │               │   │
                       │                     Verifier(qwen-plus)┘   │
                       │                     （校验失败带反馈重生成）  │
                       └────────────────────────────────────────────┘
                              │检索
             ┌────────────────┴──────────────────┐
             │  混合检索: Milvus(HNSW,向量)        │
             │          + BM25(jieba 关键词)      │
             │  → RRF 融合 → gte-rerank-v2 重排   │
             │  → 相关分阈值过滤（防幻觉）           │
             └───────────────────────────────────┘
        依赖: Milvus 2.4 · Redis(会话/限流) · Prometheus(可观测)
        模型: 通义千问 qwen-turbo/plus/max · qwen-vl-plus · text-embedding-v3 · gte-rerank-v2
```

### Agent 工作流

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
    Verifier -->|通过或达上限| Done["返回答案 + Citations"]
    Vision --> Done
    General --> Done
    Fallback --> Done
    Done --> W["写回 Redis 会话历史"]
```

### 核心设计决策

| 关注点 | 方案 |
|--------|------|
| 成本可控 | 模型分层：路由/通用问答用 turbo，识图用 vl-plus，专家/校验用 plus，仅最终生成用 max；token 消耗打点 Prometheus |
| 防幻觉 | 重排分阈值过滤 + 无命中兜底话术 + Verifier 事实校验回环（最多重生成 2 次） |
| 精确匹配 | SKU/型号类查询靠 BM25 补足向量检索短板，RRF 免调参融合 |
| 数据新鲜度 | chunk 内容哈希幂等 upsert，文档更新自动清理陈旧 chunk，摄取接口与前端手动入库支持增量 |
| 可追溯 | 回答带 [n] 引用标注，响应返回 citations（doc_id + 标题路径 + 相关分） |
| 可观测性 | 端到端/分阶段延时直方图、意图分布、检索空命中率、token 成本、活跃会话数 |
| 高可用 | healthz/readyz 探针、LLM 调用指数退避重试、重排失败降级保序 |

### 意图分类

| Intent | 路由目标 | 说明 |
|--------|---------|------|
| `product_spec` | Retriever → Expert → Answer | 产品规格查询（实例规格、CPU/内存/网络参数） |
| `pricing` | Retriever → Expert → Answer | 定价、计费方式、折扣、账单问题 |
| `gpu_selection` | Retriever → Expert → Answer | GPU 选型、推荐、对比 |
| `troubleshooting` | Retriever → Expert → Answer | 故障排查、报错、性能问题 |
| `best_practice` | Retriever → Expert → Answer | 架构建议、最佳实践、操作指南 |
| `vision` | Vision (qwen-vl-plus) | 图片理解 / 图文问答 |
| `general` | Chitchat (qwen-turbo) | 通用知识/写作/翻译/编程/生活常识 |
| `chitchat` | Chitchat (qwen-turbo) | 问候、寒暄、闲聊 |

## 技术栈

| 层级 | 技术/组件 | 作用 |
|------|----------|------|
| API 服务 | FastAPI / Uvicorn | 聊天、知识库管理、摄取、健康检查、指标 |
| Agent 编排 | LangGraph | Router/Retriever/Expert/Answer/Verifier 多节点流程 |
| LLM | 通义千问 (OpenAI 兼容协议) | qwen-turbo/plus/max 分层调用 + qwen-vl-plus 视觉 |
| Embedding | text-embedding-v3 (1024d) | 文档与查询向量化 |
| Rerank | DashScope gte-rerank-v2 | 检索结果重排序 |
| 向量库 | Milvus 2.4 (HNSW + COSINE) | 存储 chunk 向量和元数据 |
| 关键词检索 | jieba + rank-bm25 | 弥补 SKU/型号精确匹配 |
| 会话/限流 | Redis | 多轮历史 + 固定窗口计数器 |
| 可观测性 | structlog + prometheus-client | JSON 日志 + 延时/token/空命中指标 |
| 部署 | Docker Compose | API + Redis + Milvus(etcd+minio) + Prometheus |

## 数据流

### 问答链路

```
用户问题 → [限流检查] → [读取 Redis 会话历史]
  → Router (意图分类 + 查询改写)
    ├─ vision?     → VisionAgent (图文问答) ──────────────────────┐
    ├─ 通用/闲聊?   → ChitchatAgent (轻量直答) ────────────────────┤
    └─ 业务问题?    → RetrieverAgent (混合检索)                     │
                       ├─ 无命中 → Fallback ──────────────────────┤
                       └─ 有命中 → ExpertAgent → AnswerAgent       │
                                     ↑                    ↓       │
                                     └── VerifierAgent ←──┘       │
                                            ↓ 通过                  │
                       ┌──────────────────────────────────────────┘
                       ↓
                  [写回 Redis 会话] → 返回 {answer, citations, verified, latency_ms}
```

### 知识摄取链路

```
Markdown 文档 → [python-frontmatter 读取 category]
  → chunk_markdown (标题层级分块 + token 二次切分)
  → [chunk_hash 去重: 已存在跳过，新增 embedding]
  → upsert Milvus
  → [delete_stale: 清理文档中已消失的旧 chunk]
  → rebuild BM25 内存索引
```

## 目录结构

```
RAG_Multiagent/
├── app/
│   ├── __init__.py        # LangChain debug 兼容修复
│   ├── config.py          # 全局配置（pydantic-settings）
│   ├── llm.py             # LLM/Embedding/Rerank 客户端（重试+token 计量）
│   ├── main.py            # FastAPI 入口（含 kb 管理端点）
│   ├── memory.py          # Redis 会话记忆（多轮历史 + TTL）
│   ├── ratelimit.py       # Redis 固定窗口限流
│   ├── observability.py   # structlog + Prometheus 指标
│   ├── schemas.py         # Pydantic 请求/响应模型
│   ├── static/
│   │   └── index.html     # 单页前端（聊天 + 知识库管理）
│   ├── agents/
│   │   ├── state.py       # LangGraph 状态与意图定义
│   │   ├── nodes.py       # Router/Retriever/Expert/Answer/Verifier/Fallback/Vision 节点
│   │   └── graph.py       # 图编排（条件分支 + 自修复回环）
│   └── rag/
│       ├── chunking.py    # Markdown 层级分块（标题路径注入 + token 二次切分）
│       ├── vector_store.py # Milvus 集合管理/检索/增量去重
│       ├── retriever.py   # 混合检索（向量+BM25+RRF+重排+阈值）
│       ├── ingest.py      # 增量摄取管道
│       └── kb_manager.py  # 知识库文件保存/列表/分段预览
├── data/
│   ├── knowledge_base/    # 样例知识库（Markdown + frontmatter 分类）
│   └── eval/              # 评估集 (golden_qa.json)
├── configs/
│   └── prometheus.yml     # Prometheus 抓取配置
├── scripts/
│   ├── run_ingest.py      # 摄取 CLI
│   ├── evaluate.py        # 检索 hit@5 + LLM 裁判评估
│   ├── start_server_8001.cmd
│   └── restart_server_8001.cmd
├── docs/
│   ├── project_architecture_analysis.md  # 架构分析文档
│   └── RAG_Multiagent_开机启动步骤.md     # 开机启动指南
├── tests/
│   └── test_core.py       # 无外部依赖单元测试 (17 cases)
├── docker-compose.yml     # 完整部署编排
├── Dockerfile             # API 服务镜像 (4 workers)
├── requirements.txt       # Python 依赖
├── .env.example           # 环境变量模板
└── .gitignore
```

## 快速开始

### 前置条件

- Docker Desktop（运行中）
- Python 3.11+
- 有效的 [DashScope API Key](https://dashscope.console.aliyun.com/)

### 1. 启动依赖（Milvus + Redis + Prometheus）

```bash
docker compose up -d milvus redis prometheus
```

首次启动需拉取镜像，等待约 2-5 分钟。验证容器状态：

```bash
docker compose ps
# 预期: rag-milvus, rag-redis, rag-prometheus, milvus-etcd, milvus-minio 均为 running
```

### 2. 配置环境

```bash
cp .env.example .env
# 编辑 .env，填入 DASHSCOPE_API_KEY=sk-xxxxxxxx
pip install -r requirements.txt
```

### 3. 摄取知识库

```bash
python -m scripts.run_ingest data/knowledge_base
```

### 4. 启动服务

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
# 或整体容器化: docker compose up -d
```

### 5. 调用

```bash
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "训练 70B 模型选什么 GPU，一小时多少钱？", "session_id": "demo-session-001"}'
```

响应包含 `answer`（带 [n] 引用）、`intent`、`citations`（溯源）、`verified`（校验状态）、`latency_ms`。

前端输入区支持选择文本回答模型：快速（qwen-turbo）、均衡（qwen-plus）、高质量（qwen-max）。该选择会影响通用问答与 RAG 最终生成；图片识别请求仍自动使用视觉模型 qwen-vl-plus。

前端顶部可切换"聊天 / 知识库"。知识库页支持手动录入文本、读取本地 `.md/.txt`、编辑已有文档、保存并入库、单篇入库、一键入库、出库删除向量、删除源文件和预览 chunk 分段。

## 测试与评估

```bash
pytest tests/ -v                 # 单元测试（无需外部服务）
python -m scripts.evaluate       # 端到端评估（需 Milvus + API Key）
```

## API 一览

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/api/v1/chat` | 多轮问答（限流 30/min/调用方，支持 image_data_url 多模态） |
| POST | `/api/v1/ingest` | 增量摄取知识库（建议内网+鉴权） |
| POST | `/api/v1/kb/ingest` | 知识库页面一键入库别名 |
| GET | `/api/v1/kb/documents` | 列出知识库文档与入库状态 |
| POST | `/api/v1/kb/documents` | 保存手动文档，可选立即入库 |
| GET | `/api/v1/kb/documents/{doc_id}` | 读取单篇文档内容，用于编辑 |
| POST | `/api/v1/kb/documents/{doc_id}/ingest` | 单篇文档手动入库 |
| POST | `/api/v1/kb/documents/{doc_id}/out` | 单篇文档出库，仅删除向量 |
| GET | `/api/v1/kb/documents/{doc_id}/chunks` | 预览文档 chunk 分段 |
| DELETE | `/api/v1/kb/documents/{doc_id}` | 删除源文件并同步删除向量 |
| DELETE | `/api/v1/session/{id}` | 清除会话记忆 |
| GET | `/healthz` · `/readyz` | 存活/就绪探针 |
| GET | `/metrics` | Prometheus 指标 |

## 可观测性指标

| 指标 | 类型 | 说明 |
|------|------|------|
| `rag_requests_total` | Counter | 请求总数，按 intent/status 标签 |
| `rag_request_latency_seconds` | Histogram | 端到端延时分布 |
| `rag_stage_latency_seconds` | Histogram | router/retrieve/rerank/expert/answer/verify 各阶段延时 |
| `rag_llm_tokens_total` | Counter | LLM token 消耗，按 model/kind 标签 |
| `rag_retrieval_empty_total` | Counter | 检索无命中次数 |
| `rag_active_sessions` | Gauge | 活跃会话数 |

## 生产部署要点

- **扩容**：API 层无状态（会话在 Redis），横向扩容即可；4 worker × N 副本支撑峰值并发 200
- **限流分层**：网关层全局限流 + 应用层单调用方限流（当前实现）
- **知识更新**：低频资料可在前端知识库页手动入库；批量资料可由 CI 监听文档仓库变更 → 调用 `/api/v1/ingest` 增量摄取，内容哈希保证只处理变更部分
- **BM25 索引**：当前为进程内存实现（中型规模适用）；语料超 10 万 chunk 建议迁移 Elasticsearch/OpenSearch
- **告警建议**：p99 延时 > 8s、检索空命中率 > 15%、verify 失败率 > 10%、token 日消耗超预算
- **安全**：管理接口（ingest/kb）建议仅内网开放并加 admin token；`.env` 文件切勿提交到版本控制

## 演进路线

### 短期
- 给管理接口添加鉴权
- 流式回答接口（`chat_stream` 已实现，待接入 `/api/v1/chat/stream`）
- 将 `updated_at` 返回至 citations

### 中期
- 接入实时价格/库存/公告 API
- 增加 freshness guard（高时效数据优先查实时 API）
- 业务关键词配置外置化

### 长期
- BM25 迁移 Elasticsearch/OpenSearch
- 摄取改为异步任务队列
- 建立自动化评估流水线
- 用户反馈闭环（低置信/失败样本沉淀）

## 更多文档

- [项目架构分析](docs/project_architecture_analysis.md) — 完整的背景、设计决策、风险评估
- [开机启动步骤](docs/RAG_Multiagent_开机启动步骤.md) — Windows 环境下的日常操作指南

## License

MIT
