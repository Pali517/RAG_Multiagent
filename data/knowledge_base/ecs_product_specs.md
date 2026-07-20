---
category: product
---

# 云服务器 ECS 产品规格手册

## 通用计算型 g8i

基于第五代至强可扩展处理器（Emerald Rapids），主频 2.7GHz，全核睿频 3.2GHz。

| 规格 | vCPU | 内存 | 网络基础带宽 | 网络突发带宽 | 云盘 IOPS 上限 |
|------|------|------|--------------|--------------|----------------|
| ecs.g8i.large | 2 | 8GB | 1Gbps | 10Gbps | 2万 |
| ecs.g8i.xlarge | 4 | 16GB | 1.5Gbps | 10Gbps | 3万 |
| ecs.g8i.2xlarge | 8 | 32GB | 2.5Gbps | 10Gbps | 5万 |
| ecs.g8i.4xlarge | 16 | 64GB | 5Gbps | 12Gbps | 10万 |
| ecs.g8i.8xlarge | 32 | 128GB | 10Gbps | 16Gbps | 15万 |

适用场景：Web 应用、中小型数据库、企业办公应用、开发测试环境。

## 计算型 c8i

CPU 内存比 1:2，适合计算密集型负载。

| 规格 | vCPU | 内存 | 网络基础带宽 |
|------|------|------|--------------|
| ecs.c8i.xlarge | 4 | 8GB | 1.5Gbps |
| ecs.c8i.4xlarge | 16 | 32GB | 5Gbps |
| ecs.c8i.16xlarge | 64 | 128GB | 32Gbps |

适用场景：高性能 Web 前端、批处理、视频编码、基因计算。

## GPU 计算型实例

### gn8v-tee（H100 机型）
- GPU：NVIDIA H100 80GB HBM3，单机最多 8 卡，NVLink 4.0 全互联（900GB/s）
- CPU：至强 Sapphire Rapids，vCPU 32~256 核
- 网络：最高 160Gbps RDMA（eRDMA），支持 GPUDirect RDMA
- 本地盘：可选 8 × 3.84TB NVMe SSD
- 支持机密计算（TEE），满足数据合规场景

### gn7e（A100 机型）
- GPU：NVIDIA A100 80GB HBM2e，单机 1/4/8 卡可选，NVLink 3.0（600GB/s）
- 网络：最高 64Gbps，支持 eRDMA
- 适用：大模型训练与微调、HPC 仿真

### gni2（L20 机型）
- GPU：NVIDIA L20 48GB GDDR6，单机 1/2/4 卡
- 网络：最高 32Gbps
- 适用：LLM 推理、Stable Diffusion 图像生成、视频处理

## 实例规格族选择速查
- 内存密集（Redis、大表 JOIN）→ r8i（1:8 内存比）
- 通用均衡 → g8i（1:4）
- 计算密集 → c8i（1:2）
- AI 训练 → gn8v-tee / gn7e
- AI 推理 → gni2 / gn6i
