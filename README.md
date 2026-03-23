# SGLang P/D 分离与单机性能对比实验报告

本项目基于 **SGLang** 框架，在 **RTX 5060 Ti (16G)** 与 **RTX 4070 Laptop (8G)** 异构设备上实现了 **Prefill/Decode 分离 (P/D Disaggregation)** 架构，并与单机部署进行了深度性能对比测试。

---

## 1. 实验环境

| 维度 | Prefill 节点 (Desktop) | Decode 节点 (Notebook) |
| :--- | :--- | :--- |
| **硬件** | NVIDIA RTX 5060 Ti (16GB) | NVIDIA RTX 4070 Laptop (8GB) |
| **IP 地址** | 192.168.0.106 | 192.168.0.101 |
| **网络状况** | 千兆网口 (iperf3 实测有效带宽 ~80Mbps) | 千兆网口 |
| **模型版本** | Qwen2.5-3B-Instruct (FP8) | Qwen2.5-3B-Instruct (FP8) |

---

## 2. 部署步骤 (P/D 分离模式)

### 步骤 1: 启动 Prefill Server (Desktop)
```bash
python -m sglang.launch_server \
    --model-path ~/models/Qwen2.5-3B-Instruct \
    --host 192.168.0.106 \
    --port 30000 \
    --disaggregation-mode prefill \
    --disaggregation-transfer-backend mooncake \
    --disaggregation-bootstrap-port 8998 \
    --mem-fraction-static 0.8 \
    --quantization fp8
```

### 步骤 2: 启动 Decode Server (Notebook)
```bash
python -m sglang.launch_server \
    --model-path ~/models/Qwen2.5-3B-Instruct \
    --host 0.0.0.0 \
    --port 30001 \
    --disaggregation-mode decode \
    --disaggregation-transfer-backend mooncake \
    --disaggregation-bootstrap-port 8998 \
    --mooncake-ib-device 192.168.0.106:12001 \
    --mem-fraction-static 0.5 \
    --quantization fp8
```

### 步骤 3: 启动 Router (Notebook)
```bash
python -m sglang_router launch \
    --pd-disaggregation \
    --prefill [http://192.168.0.106:30000](http://192.168.0.106:30000) \
    --decode [http://192.168.0.101:30001](http://192.168.0.101:30001) \
    --host 0.0.0.0 \
    --port 8000
```

---

## 3. 性能实测结果对比

**测试参数**: `--num-prompts 100 --random-input-len 512 --random-output-len 200 --max-concurrency 8`

| 关键指标 | P/D 分离 (Disagg) | Notebook 单机 (Local) | 差异分析 |
| :--- | :--- | :--- | :--- |
| **Mean TPOT (逐字延迟)** | **15.24 ms** | 18.02 ms | P/D 模式生成效率更高 |
| **P99 ITL (打字流畅度)** | **17.24 ms** | 56.54 ms | **P/D 模式极其平滑，无卡顿** |
| **Max ITL (最大抖动)** | **167.02 ms** | 233.40 ms | 稳定性大幅提升 |
| **Mean TTFT (首字延迟)** | 11.06 s | **0.61 s** | 受限于 80Mbps 网络带宽瓶颈 |
| **吞吐量 (Throughput)** | 225.22 tok/s | **1193.95 tok/s** | 单机本地访问 KVCache 无需传输 |

---

## 4. 实验结论

1. **稳定性是 P/D 分离的核心优势**：
   在 P/D 模式下，`P99 ITL` 表现极其优秀（17ms），这意味着即便在高并发场景下，Token 的生成节奏也非常均匀。单机模式由于 Prefill 和 Decode 任务抢占显存带宽，会导致明显的“打字机卡顿”。

2. **网络带宽是跨机部署的瓶颈**：
   实测 iperf3 带宽约为 80Mbps。由于 P/D 分离需要跨机搬运大量的 KVCache 数据，较窄的带宽导致了 TTFT（首字延迟）显著增加。若升级至万兆网络，P/D 模式将具备全面超越单机的潜力。

3. **异构硬件分工优化**：
   通过 P/D 分离，成功利用了显存较大的 Desktop (16G) 处理高算力的 Prefill 任务，保护了显存较小的 Notebook (8G) 专注于推理生成，实现了异构设备的最优分工。

---

## 5. 测试命令
```bash
python -m sglang.bench_serving \
    --backend sglang \
    --host 127.0.0.1 \
    --port 8000 \
    --num-prompts 100 \
    --random-input-len 512 \
    --random-output-len 200 \
    --max-concurrency 8 \
    --disable-tqdm
```
