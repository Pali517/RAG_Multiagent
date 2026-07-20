---
category: troubleshooting
---

# GPU 实例常见故障排查手册

## 驱动与 CUDA 问题

### nvidia-smi 报错 "NVIDIA-SMI has failed"
现象：登录实例后执行 `nvidia-smi` 提示无法与驱动通信。

排查步骤：
1. 确认驱动是否安装：`lsmod | grep nvidia`，无输出说明内核模块未加载
2. 检查内核版本是否与驱动匹配：`uname -r` 对比 `/usr/src/` 下的驱动源码版本
3. 若最近执行过 `yum update` / `apt upgrade` 升级了内核，需重新安装匹配的驱动，或使用 DKMS 自动重编译
4. 快速恢复：重装官方镜像市场中的 "GPU 驱动预装镜像"，或执行自动安装脚本 `auto_install_gpu_driver.sh`

### CUDA out of memory
现象：训练任务报 `torch.cuda.OutOfMemoryError`。

排查步骤：
1. `nvidia-smi` 查看是否有残留进程占用显存，必要时 `kill -9 <pid>`
2. 降低 batch size 或启用梯度累积
3. 启用混合精度训练（AMP）可减少约 40% 显存
4. 单卡不足时改用多卡 + DeepSpeed ZeRO-2/3 或张量并行

## 网络与互联问题

### 多卡训练 NCCL 报错 "NCCL timeout"
排查步骤：
1. 检查 NVLink 状态：`nvidia-smi nvlink -s`，异常时提交工单更换物理机
2. 跨机训练确认安全组放通 NCCL 通信端口（默认全部内网端口）
3. 设置 `NCCL_DEBUG=INFO` 复现，根据日志中的 ring/tree 构建失败位置定位
4. 跨可用区训练延时高属预期，建议同可用区部署

### 实例间带宽达不到标称值
1. 确认实例规格的基础带宽与突发带宽区别（如 gn7e.32xlarge 基础 32Gbps）
2. 使用 `iperf3` 多流测试：单流受限于单连接调度，需 `-P 8` 以上并发流
3. 检查是否开启了 eRDMA，AI 训练场景建议开启以获得低延时

## 实例生命周期问题

### 抢占式实例被回收导致训练中断
最佳做法：
1. 监听实例元数据中的回收通知（提前 5 分钟）：`curl http://100.100.100.200/latest/meta-data/instance/spot/termination-time`
2. 收到通知后立即保存 checkpoint 到 OSS 或 NAS
3. 配合弹性伸缩组自动补充新实例并从 checkpoint 恢复
