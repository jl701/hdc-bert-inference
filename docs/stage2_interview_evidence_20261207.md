# 技术成果与面试证据清单

本清单截至 2026-12-07；不直接修改简历。每项量化结论以 [完整报告](stage2_results_20261207.md)、[机器可读结果](stage2_results_20261207.json) 和原始运行记录为依据。

## 可以使用的真实成果

| 技术 | 实际完成 | 可核验证据／限制 |
| --- | --- | --- |
| TensorRT-RTX | 异构 Narrow BERT ONNX 转换、强类型 FP16、动态 profile、非默认 CUDA stream、引擎缓存、分类服务 | 同权重 N1 B32/T128 相对 FP16 CUDA Graph，P50 下降 40.66%，吞吐提升 69.58%；不是对比低效 Eager 得到的数字 |
| ONNX Runtime CUDA | CUDA EP、GPU IOBinding、stream ordering、operator placement 核验 | 完整 Validation 准确率与误差记录；有真实运行，但性能未胜出 |
| Quantization | 训练集校准 INT8 W8A8、QDQ、per-channel weight、INT32 bias 常量折叠 | CPU 等价性和 GPU 验证成功；准确率不合格，不能写成量化上线收益 |
| CUDA Graph | Dense/Narrow 固定 shape，MoE 图内实时路由与 GPU packing | MoE B32 路由证据见报告；B1 不满足原路由门槛 |
| Triton Kernel / grouped GEMM | 从成熟 vLLM 源码适配非门控 GELU MoE，GPU counts/offsets/packing，避免主机读取计数 | 相对原 Packed MoE，B32 P50 下降 15.44%；准确标注源码改编，不称从零设计工业 kernel |
| torch.compile | 在当前 Windows/SM120 上实际运行固定 shape fullgraph | 已评测但不是最佳后端；不能泛称编译一定加速 |
| Dynamic Batching / Inference Serving | FastAPI、限长/限队列、length buckets、0/2ms coalescing、单 GPU worker、loopback HTTP 基准 | 3×1024 请求、多并发、纯模型与端到端延迟分别统计；不是互联网生产部署 |
| 性能诊断 | Router/dispatch 微基准、CPU-GPU 同步分析、框架 placement、显存/功耗/温度采样 | 未取得完整 CUPTI/Nsight kernel trace；不能写成已完成 Nsight 优化 |

## 候选简历表述（选择后再使用）

- 将已训练的逐层异构 BERT 分类器转换为 TensorRT-RTX FP16 引擎，保持约 95% Validation Accuracy；在 RTX 5050 Laptop、Batch 32、长度 128 下，相对同权重同精度 CUDA Graph，P50 降低 40.66%，通过五轮重复评测。
- 在固定总参数预算 MoE 中改编成熟 Triton grouped GEMM 与 GPU token packing，消除主机 expert-count 读取，使整模型支持实时路由 CUDA Graph；相对原 Packed MoE，Batch 32 P50 降低 15.44%。B1 路由不一致，不作为同语义成果。
- 构建本地 FastAPI 分类推理服务，支持有界队列、动态合批和长度分桶，分离 HTTP、排队、tokenizer、数据传输与 GPU 时间；在并发32、每请求一条文本的三轮评测中达到 **1244 texts/s**，相对同引擎固定长度逐请求服务吞吐为 **2.84 倍**、P50 从 **72.36ms 降至 25.28ms**，测压零错误。单请求 P50 3.16ms，冻结后的 Test Accuracy 94.64%。限定为该本机负载，不能混用静态多文本请求或声称生产SLA。

## 面试追问与回答要点

1. **为什么没有直接换成标准 BertForSequenceClassification？** 原项目分类器使用 final CLS→linear，标准 pooler 会增加 dense+tanh；N1 还存在前后层 FFN width 不同。必须严格加载权重并检查数值，不能只改 config 名称。
2. **怎样保证引擎真正跑 GPU？** ORT 读取 profiler 的 provider placement，拒绝浮点模型算子 CPU fallback；用 CUDA IOBinding，处理 producer/consumer streams 和 tensor 生命周期。GPU 可见、加载 CUDA provider，不等于全部计算就在 GPU。
3. **为什么低 FLOPs 的 MoE 以前更慢？** 主机读取 expert counts 导致同步，dynamic gather/scatter 和小 GEMM 效率不足。新实现保留 counts/offsets 在 GPU，按专家分组执行，并用 CUDA Graph 减少逐 kernel 的 CPU 提交开销。
4. **为什么要检查路由而不只比较预测？** 上游浮点差异可能改变下游 argmax 专家。B1 预测一致却发生路由分歧，按预定门槛排除，不能为速度结果放宽要求。
5. **CUDA Graph 如何支持动态路由？** 图的最大缓冲区和启动网格固定，GPU 数据中的 counts/offsets/ids 每次重算；kernel 在设备端按有效 tile 执行。图不是缓存某批样本的 expert 选择。
6. **和 vLLM 有什么关系？** 实际复用了并适配 vLLM 的 Apache-2.0 Triton 算子源码；vLLM Pooling/分类服务只完成 adapter 和 CPU 合约测试，Linux/WSL 环境未打通。没有 PagedAttention、KV cache 或 speculative decoding 成果。
7. **等参数的定义是什么？** 保留专家总 FFN 矩阵权重，加 Router 后 A 增加 9,228 参数、约 0.0085%；给出实际参数总量。每 token 激活矩阵参数减少，不代表 GPU 不需要存储所有 experts。
8. **为什么 INT8 没上线？** 从训练数据校准，真实 GPU 验证 Accuracy 93.5167%，违反 1pp 门槛；保留转换与性能限制证据，FP16 是本轮更可靠方案。
9. **动态合批为什么可能增加延迟？** 需要等待更多请求，还存在 GPU backlog；2ms 是调度器的目标截止时间，不是墙钟硬上限，线程唤醒也会超时。并发和服务分布决定收益，分别比较 0ms、2ms、direct 和 static batch。
10. **如何避免把 padding 收益归于 MoE？** MoE 主实验固定 T128/compute_all；服务单独对比无分桶与分桶，并统计执行 token 数。tile 补齐 FLOPs 又独立记录。
11. **如何防止数据泄露或 Test 调参？** 权重和数据全部本地；GPU worker 网络阻断，HTTP 前端仅 loopback；校准 train、选型 validation、冻结 hash 后一次 Test。日志不记录原始请求文本。
12. **为什么没有直接叠加 HDC 所有机制？** 更复杂的路由会破坏静态图和引擎融合，并增加调度成本。先确认独立机制的质量与强基线性能；当前部署证据支持 Narrow，后续优先 Early Exit + Narrow。

## 暂时不适合写入简历的说法

- “已部署 vLLM 分类服务”“用 PagedAttention 加速 BERT 分类”。
- “FlashInfer/CUTLASS 已优化”“自研完整 CUDA 推理框架”。
- “INT8 在保持精度下成功上线”“四专家比同预算 Narrow 更准确”。E4 200 步早停，N768 500 步，不能这么比较。
- “MoE 所有 Batch 均同语义加速”“严格零额外参数”“FLOPs 减少等于实际延迟减少”。
- “生产级高可用服务”“满足外网 SLA”“跨硬件普遍优于 Dense”。本轮是受控本机部署验证。
- “长度分桶在所有输入上均通过数值容差”。它在Validation通过，但独立Test出现容差超界；质量门槛通过、性能结果真实，不等于数值合同已经完全满足。
