# RAG_Multiagent 每次开机启动步骤

适用项目路径：

```powershell
D:\code\train\project\trae_obj\RAG_Multiagent
```

## 一、开机后先确认环境

1. 打开 Docker Desktop，等待 Docker 处于 Running 状态。
2. 打开 PowerShell，进入项目目录：

```powershell
cd /d D:\code\train\project\trae_obj\RAG_Multiagent
```

如果在 PowerShell 中 `cd /d` 报错，可以改用：

```powershell
Set-Location D:\code\train\project\trae_obj\RAG_Multiagent
```

3. 确认 `.env` 文件存在，并且里面已经配置：

```text
DASHSCOPE_API_KEY=你的通义千问 DashScope Key
MILVUS_URI=http://localhost:19530
REDIS_URL=redis://localhost:6379/0
```

不要把真实 API Key 发给别人，也不要提交到 Git。

## 二、启动依赖服务

项目依赖 Milvus、Redis、Prometheus。每次电脑重启后，先执行：

```powershell
docker compose up -d milvus redis prometheus
```

如果是第一次启动，Docker 会拉取镜像，等待时间会比较长。

检查容器状态：

```powershell
docker compose ps
```

正常情况下应能看到这些服务处于运行状态：

```text
rag-milvus
rag-redis
rag-prometheus
milvus-etcd
milvus-minio
```

## 三、启动后端 API 服务

推荐使用项目已有脚本启动。这个脚本会先检查 `8001` 端口上的服务是否已经运行，如果已经运行就不会重复启动。

```powershell
scripts\start_server_8001.cmd
```

启动成功后，服务地址是：

```text
http://127.0.0.1:8001
```

如果需要强制重启服务，使用：

```powershell
scripts\restart_server_8001.cmd
```

## 四、打开页面

浏览器访问：

```text
http://127.0.0.1:8001
```

页面顶部可以切换：

- 聊天
- 知识库

## 五、健康检查

检查 API 是否活着：

```powershell
Invoke-WebRequest http://127.0.0.1:8001/healthz -UseBasicParsing
```

检查依赖是否就绪：

```powershell
Invoke-WebRequest http://127.0.0.1:8001/readyz -UseBasicParsing
```

也可以直接在浏览器打开：

```text
http://127.0.0.1:8001/healthz
http://127.0.0.1:8001/readyz
```

## 六、知识库入库

如果 Milvus 是第一次启动，或者知识库内容有更新，需要执行一次入库：

```powershell
.venv\Scripts\python.exe -m scripts.run_ingest data\knowledge_base
```

也可以在网页的“知识库”页面中手动保存文档并入库。

## 七、常用访问地址

| 用途 | 地址 |
| --- | --- |
| 前端页面 | http://127.0.0.1:8001 |
| API 存活检查 | http://127.0.0.1:8001/healthz |
| API 就绪检查 | http://127.0.0.1:8001/readyz |
| Prometheus | http://127.0.0.1:9090 |
| Milvus 端口 | localhost:19530 |
| Redis 端口 | localhost:6379 |

## 八、停止服务

停止 API 服务：

```powershell
scripts\restart_server_8001.cmd
```

如果只是想关闭当前 API 窗口，可以在运行 API 的命令行窗口按：

```text
Ctrl + C
```

停止 Docker 依赖服务：

```powershell
docker compose stop
```

如果想停止并删除本项目创建的容器网络，但保留数据卷：

```powershell
docker compose down
```

## 九、常见问题

### 1. 访问页面失败

先检查 API 是否启动：

```powershell
Invoke-WebRequest http://127.0.0.1:8001/healthz -UseBasicParsing
```

如果失败，重新执行：

```powershell
scripts\restart_server_8001.cmd
```

### 2. readyz 失败

通常是 Milvus 或 Redis 没启动好。先看容器：

```powershell
docker compose ps
```

然后重新启动依赖：

```powershell
docker compose up -d milvus redis prometheus
```

### 3. 问答时报模型或鉴权错误

检查 `.env` 里的 `DASHSCOPE_API_KEY` 是否有效，且不要包含多余空格或换行。

### 4. 端口 8001 被占用

直接执行重启脚本，它会杀掉正在监听 `8001` 的进程并重新启动：

```powershell
scripts\restart_server_8001.cmd
```

## 十、最短启动清单

每天开机后，通常只需要这几步：

```powershell
Set-Location D:\code\train\project\trae_obj\RAG_Multiagent
docker compose up -d milvus redis prometheus
scripts\start_server_8001.cmd
```

然后打开：

```text
http://127.0.0.1:8001
```
