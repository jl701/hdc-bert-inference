# HDC-BERT 第二阶段实验报告

日期：2026-12-07（上海）。工作目录 `C:/Msc_DSML/NLP/hdc-moe-20261205`，分支 `codex/hdc-moe-20261205`，承接 `a995e68`。本报告记录实际执行证据；未部署的技术不计成果。原始训练、权重、实验记录均保留，未修改简历。

## 1. 结果与推荐

推荐部署候选为 **Narrow N1 + TensorRT-RTX FP16**，服务配置冻结为 `dynamic_bucket0`。在相同 N1 权重、FP16、B32/T128 下，相对 PyTorch CUDA Graph，五轮平均配对 P50 降低 **40.66%**，吞吐提高 **69.58%**。这是后端收益，另有独立的结构压缩、Padding 与调度对照。

MoE 的 GPU 端 dispatch + Triton grouped GEMM + CUDA Graph，在 B32 相对原 Packed MoE 的 P50 降低 **15.44%**。相对 Dense BF16 CUDA Graph，P50 降低 **8.92%**、吞吐提高 **9.59%**，预设综合加速门槛 **通过**。B1 实时路由不一致，不能作为同语义加速成果。即使局部场景通过门槛，MoE 仍需与更快的 Narrow/TensorRT 部署路线区分，不能宣称工业部署总体最优。

最终本机服务在并发32、每请求一条文本时，端到端 P50/P95/P99 为 **25.28/34.50/40.00 ms**、吞吐 **1243.7 texts/s**；相对相同引擎的固定长度逐请求服务，三轮均值吞吐为 **2.84 倍**。单请求 P50 **3.16 ms**，最终部署配置 Test Accuracy **94.6447%**。服务收益来自调度及 Padding，不能计入 MoE 算法收益。

注意：分桶在独立Test上的逐logit数值门槛未全通过，详见第8节。保留服务候选及所有结果，不将验证集选型成功写成生产验收完成。

四专家 pilot 因专家塌缩早停；INT8 W8A8 因准确率损失超标淘汰。vLLM/Linux 路线受 WSL 权限阻塞，已交付适配器和 CPU 合约测试，但未实际运行 vLLM 服务。未新增 D1/N1/A 正式训练。

## 2. 数据、模型与公平性

- AG News：原 train 114,000 / validation 6,000 / test 7,600；训练、校准、超参数和后端选择仅用 train/validation。最后配置冻结后才打开 Test，未根据 Test 重新调参。
- RTX 5050 Laptop 8 GB，SM120，Windows/WDDM；driver 610.74，PyTorch 2.10.0+cu128，Python 3.13.11。所有 GPU 作业串行，同一累计六小时账本。
- 复用三组 3 epoch / 10,689 update 的正式权重，D1/N1/A 的原始源码和 checkpoint hash 保持不变。N1 仅后六层 FFN 为 1536，前六层仍为 3072。
- 分类头为 **最后一层 CLS 直接进入 linear**，没有标准 Hugging Face BERT pooler 的 dense+tanh。ONNX 保留逐层异构 FFN；vLLM 需要独立的 direct-CLS 适配器。
- Eager/Graph 使用 SDPA；ONNX 表达相同 masked attention 数学语义。FP16 与 BF16 分组对照，不能将精度差异当作单一引擎收益。
- 主模型计时：GPU resident input、长度 128、compute_all、包含同步后的 wall latency，排除 tokenizer/H2D/HTTP；每次构建单独报告，warmup 30，正式 5 轮×1,000 次，配置顺序按固定随机种子轮换。Throughput 另行连续提交测量，未用 Batch/P50 代替。
- 5% 门槛：同轮 P50 至少改善 5% 或 throughput 至少改善 5%，各轮改善方向一致，平均配对 P95/P99 比不超过 1.05；B1/B32 为主，B8 为补充。MoE 还必须通过原有路由和数值门槛。

## 3. 完整模型正式测速

表内为五轮统计量的均值；每轮范围、全部 P95/P99、显存和门槛判断见 [JSON](stage2_results_20261207.json) 与 [CSV](stage2_engine_results_20261207.csv)。A/Graph 的 B1 数字仅供诊断。

| 模型／后端／精度 | Validation Acc | B1 P50 ms | B8 P50 ms | B32 P50 ms | B32 texts/s |
| --- | --- | --- | --- | --- | --- |
| D1:cuda_graph:bf16 | 95.0167% | 1.981 | 9.464 | 34.865 | 922.0 |
| N1:cuda_graph:bf16 | 95.0000% | 1.860 | 8.104 | 29.630 | 1083.8 |
| A:packed_eager:bf16 | 95.1500% | 9.478 | 11.568 | 37.554 | 857.8 |
| A:cuda_graph:bf16 | 95.1500% | 2.151 | 8.620 | 31.755 | 1010.5 |
| D1:cuda_graph:fp16 | 95.0500% | 2.117 | 9.570 | 41.970 | 764.2 |
| N1:cuda_graph:fp16 | 94.9833% | 2.005 | 8.123 | 33.965 | 946.6 |
| D1:tensorrt_rtx:fp16 | 95.0333% | 2.163 | 7.008 | 23.507 | 1370.7 |
| N1:tensorrt_rtx:fp16 | 95.0000% | 1.857 | 6.090 | 20.154 | 1605.2 |


![推理引擎对照](stage2_figures/engine_latency.png)

| 配置 | B32 P95 ms | B32 P99 ms | Torch peak MiB | 设备 used 峰值 MiB |
| --- | --- | --- | --- | --- |
| D1:cuda_graph:bf16 | 35.454 | 36.541 | 525.9 | 2354.6 |
| N1:cuda_graph:bf16 | 30.284 | 31.473 | 496.3 | 2292.6 |
| A:packed_eager:bf16 | 38.698 | 40.656 | 586.8 | 2352.6 |
| A:cuda_graph:bf16 | 32.510 | 33.731 | 526.1 | 2352.6 |
| D1:cuda_graph:fp16 | 43.042 | 45.119 | 525.9 | 2354.6 |
| N1:cuda_graph:fp16 | 35.158 | 36.590 | 496.3 | 2294.6 |
| D1:tensorrt_rtx:fp16 | 27.307 | 30.152 | 301.6 | 2132.6 |
| N1:tensorrt_rtx:fp16 | 23.784 | 25.792 | 301.6 | 2102.6 |


Torch allocator 峰值不包含 ORT/TensorRT 的全部分配；设备 used 是进程上下文中的全设备观测，不能当作纯模型权重。RTX 笔记本会变频，原始记录包含功耗、温度、时钟与 GPU 占用；未锁频、未宣称数据中心性能。

以下框架完成兼容性和两轮筛选，性能不支持继续投入，因此未消耗正式五轮预算：

| 配置（仅 2 轮筛选） | B1 P50 ms | B32 P50 ms | Validation Acc |
| --- | --- | --- | --- |
| D1:eager:fp16 | 5.634 | 42.122 | 95.0500% |
| N1:eager:fp16 | 5.579 | 34.069 | 94.9833% |
| N1:ort_cuda:fp16 | 3.700 | 37.921 | 94.9833% |
| N1:compile:fp16 | 3.059 | 30.444 | 94.9833% |


另做两轮×256次的长度筛选，记录短输入的真实成本。这里固定截取相同 token 前缀，只研究执行形状，不据此选择新的截断策略或报告短序列准确率；服务长度分桶另有保持原有效 token 的完整验证。

| 长度 | 配置 | B1 P50 ms | B8 P50 ms | B32 P50 ms |
| --- | --- | --- | --- | --- |
| 32 | D1:cuda_graph:bf16 | 1.119 | 3.675 | 9.470 |
| 32 | N1:cuda_graph:bf16 | 1.025 | 3.271 | 8.183 |
| 32 | D1:tensorrt_rtx:fp16 | 1.320 | 2.361 | 7.088 |
| 32 | N1:tensorrt_rtx:fp16 | 1.335 | 1.908 | 6.070 |
| 64 | D1:cuda_graph:bf16 | 1.508 | 5.371 | 17.788 |
| 64 | N1:cuda_graph:bf16 | 1.252 | 4.531 | 15.353 |
| 64 | D1:tensorrt_rtx:fp16 | 1.415 | 3.839 | 13.038 |
| 64 | N1:tensorrt_rtx:fp16 | 1.603 | 3.627 | 11.271 |


## 4. 转换、量化与数值正确性

CPU ONNX FP32 在 B1/T32、B2/T64、B4/T128 与原 PyTorch logits 误差小于 4e-6，预测一致；D1 HF 权重重映射 round-trip 零误差。FP16 ONNX 用于实际 CUDA 引擎，完整 Validation 检查如下。

| 配置 | Max abs logits error | Prediction agreement | 同精度 tolerance |
| --- | --- | --- | --- |
| D1:tensorrt_rtx:fp16 | 0.028320 | 99.9833% | True |
| N1:tensorrt_rtx:fp16 | 0.027344 | 99.9833% | True |
| N1:ort_cuda:fp16 | 0.023438 | 100.0000% | True |
| N1:compile:fp16 | 0.009766 | 100.0000% | True |
| D1:tensorrt_rtx:bf16 | 0.093750 | 99.9500% | False |
| N1:tensorrt_rtx:bf16 | 0.087891 | 99.9667% | False |
| N1:tensorrt_rtx:int8 | 6.570472 | 96.2000% | None |


FP16 tolerance 为 atol=0.02、rtol=0.01；BF16 为 0.05/0.02，FP32 为 2e-4/1e-4。跨后端不能承诺逐位相等；Prediction Agreement 与 Accuracy 分别报告。TensorRT BF16 的 tolerance 未通过，保留为诊断，未改门槛或用其取代 FP16 主方案。

INT8：仅用 **128 条分层抽样训练样本** MinMax 校准，MatMul/Gemm QDQ、对称 INT8 activation、per-channel INT8 weight。N1 FP32 ONNX 379,078,964 bytes，FP16 189,681,588 bytes，原 QDQ 167,452,838 bytes；embedding 等未全量化，因此不能称整模型 4 倍压缩。TensorRT 不接受 INT32 bias DequantizeLinear，CPU 将 13 个常量 DQ 精确折叠为 FP32 initializer；至少三种形状新旧 logits 逐位一致，没有重新校准或改变数学语义。TensorRT 成功执行后 Validation Accuracy **93.5167%**，相对 95.05% 基线损失 1.5333 pp，超出 1 pp 门槛。ORT INT8 出现浮点模型算子 CPU fallback，按 GPU 对照协议拒绝计入主测速。未验证纯 weight-only INT8/FP8 的部署收益。

ORT 的首次试验暴露了 PyTorch/ORT stream 互操作错误；修复为明确的非零 stream、producer/consumer wait_stream 和 tensor lifetime 后重新通过全验证。失败记录保留。TensorRT 采用非默认 stream，并记录 build/load/first-call 成本；不把引擎构建或 warmup 混入稳定延迟。引擎文件绑定 ONNX hash、GPU、版本及动态 profile。

| 本轮建造记录 | Build 秒 | Load 秒 | 首次推理秒 | Engine MiB |
| --- | --- | --- | --- | --- |
| N1:tensorrt_rtx:fp16 | 2.071 | 2.161 | 0.387 | 187.94 |
| D1:tensorrt_rtx:fp16 | 2.275 | 2.257 | 0.560 | 214.96 |
| D1:tensorrt_rtx:bf16 | 2.223 | 1.952 | 0.514 | 214.96 |
| N1:tensorrt_rtx:bf16 | 2.177 | 0.265 | 0.190 | 187.94 |
| N1:tensorrt_rtx:int8 | 3.229 | 1.585 | 0.915 | 176.23 |


这里是本轮首次引擎建造的观测，不代表已清空系统/驱动所有缓存；之后复用 engine 的 build 时间为0，实际载入时间继续单独记录。TensorRT-RTX 还可能在首次遇到 shape 时编译，服务因此预热所有允许 shape。

## 5. Sparse MoE 执行优化

改编 vLLM Apache-2.0 的对齐与 grouped GEMM Triton 源码，按本项目非门控 exact GELU、输入 bias、共享输出 bias、`E*p_top1` 路由缩放与原 BF16 舍入顺序适配。Residual/LayerNorm 保留原实现。**没有运行 vLLM 服务，也不是直接调用未经修改的 vLLM Fused MoE API。**

GPU 生成 expert counts、prefix offsets、token packing 和 tile metadata；GEMM 在 GPU 按 expert 分组，并将输出写回原 token 位置。无 capacity token dropping，无主机 `.item()` 决定 expert shape。全模型 CUDA Graph 每次接收新输入、实时计算 Router 和路由；没有固定住验证数据的路由来测速。两次 GEMM、GELU 等仍是多个 kernel，未冒称单一完全融合 kernel。

选定 tile 为 64×128×32；六个 tile 只在 Validation 真实 layer-7 输入及 E4 形状微基准上筛选。E2/E4 微基准覆盖 B1/8/32、现实或拆分负载、全部 token 指向同一专家，均 dropless；E4 形状实验本身不是训练后的 E4 准确率证据。

| Batch | Experts | 选定tile | FFN eager P50 ms | FFN graph P50 ms | Logits逐位相等 |
| --- | --- | --- | --- | --- | --- |
| 8 | 2 | 64x128x32 | 0.3832 | 0.2490 | True |
| 8 | 4 | 64x128x32 | 0.2670 | 0.1393 | True |
| 32 | 2 | 64x128x32 | 1.0125 | 0.9189 | True |
| 32 | 4 | 64x128x32 | 0.6179 | 0.5142 | True |


上表是每项60次调用的单层FFN tile筛选，E4使用拆分专家及构造路由，未包含整模型质量结论。B32下E4单层显示了进一步减少计算的潜力，因此才投入后面的有限pilot。初始tile、所有专家集中负载、loop/packed/Triton与图执行的完整微基准保存在结果JSON；它们不是最终tile下的正式整模型速度。

| B（T128，layer 7） | Router eager ms | Router graph ms | Packing graph ms | Packing+expert FFN graph ms |
| --- | --- | --- | --- | --- |
| 1 | 0.1338 | 0.0224 | 0.0107 | 0.0842 |
| 8 | 0.1269 | 0.0592 | 0.0121 | 0.2611 |
| 32 | 0.2950 | 0.2480 | 0.0143 | 1.0990 |


分量测试各100次、warmup20，使用真实 layer-7 输入；Router 包含线性投影、softmax、Top-1 和 gate 生成，packing 单独测 GPU 分组。组件独立调用和图捕获不是可直接相加的整模型分解；CUDA event span 也包含 host launch gaps，不等同于每个 kernel 的纯执行时间。大 Batch 时 Router 和专家 GEMM 仍有成本，GPU packing 改善并不会使 MoE 自动快于同计算预算 Narrow。

| 检查集 | Batch | 样本 | 路由分歧／总路由 | Replay max error | Live max error | 资格 |
| --- | --- | --- | --- | --- | --- | --- |
| 质量验证 | 32 | 6000 | 0/4608000 | 0.000000 | 0.000000 | True |
| 质量验证 | 1 | 128 | 81/98304 | 0.031250 | 0.234375 | False |
| 质量验证 | 8 | 128 | 0/98304 | 0.000000 | 0.000000 | True |
| 实际测速输入 | 1 | 256 | 127/196608 | 0.031250 | 0.125000 | False |
| 实际测速输入 | 8 | 256 | 0/196608 | 0.000000 | 0.000000 | True |
| 实际测速输入 | 32 | 256 | 0/196608 | 0.000000 | 0.000000 | True |


B1 的微小数值差异会改变后续专家选择，即使最终预测未变，也不满足原主实验门槛。全 Validation B32 路由检查和实际测速输入重排检查分别保存，避免用一个输入集合的正确性代替另一个。Graph replay 与同一 Triton eager 的 logits 逐位一致，但这不自动证明它与原 loop 路由一致。

| 模型 | Total Parameters | 激活的 Transformer 矩阵参数/token | T128 理想矩阵 GFLOPs/text |
| --- | ---: | ---: | ---: |
| D1 | 108,894,724 | 84,934,656 | 22.347258 |
| N1 | 94,729,732 | 70,778,880 | 18.723379 |
| A E2 Top-1 | 108,903,952 | 70,788,096 | 18.725738 |
| N768（pilot） | 87,647,236 | 63,700,992 | 16.911440 |
| E4 Top-1（早停 pilot） | 108,913,180 | 63,719,424 | 16.916158 |

A 总参数增加 9,228（约 0.0085%）；激活参数指标包含 attention/FFN/router 矩阵，不含共享 embedding 表全部参数、LN 和 attention bias。A 另有每 token 激活 FFN/router bias 36,876；CLS 分类头按样本计算。所有专家权重均驻留，激活更少不等于存储模型更小；一个 Batch 的不同 token 合起来仍可使用所有专家。

| Batch | 理想 GFLOPs/text | 含专家 tile 补齐的 GFLOPs/text | 补齐 GFLOPs/text |
| --- | --- | --- | --- |
| 32 | 18.725738 | 18.780887 | 0.055149 |
| 1 | 18.725738 | 20.437703 | 1.711964 |
| 8 | 18.725738 | 18.950461 | 0.224723 |


矩阵 FLOPs 不包含 softmax、GELU、归一化、索引、拷贝或同步。上表执行 FLOPs 进一步计入 expert tile 补齐；这是矩阵形状统计，**不是硬件指令计数器**。padding token 仍参与本项 MoE 实验，服务的长度分桶节省另行统计。原 PyTorch grouped_mm 的 fallback、BMM 容量浪费未包装成原生 grouped GEMM 成果；这里的真正分组执行来自已实际运行的 Triton kernels。

## 6. 四专家与 Narrow-768 pilot

| Pilot | 实际更新步数 | Validation Acc | Macro-F1 | 专家塌缩 |
| --- | --- | --- | --- | --- |
| N768 | 500 | 94.7167% | 0.947153 | False |
| E4T1 | 200 | 94.6333% | 0.946283 | True |


两者复用 D0、原训练子集、teacher logits、冻结范围和学习率等；E4 重新分区、router 校准并使用原负载均衡策略。E4 在连续四个 50-step 窗口存在 expert fraction < 0.1/E=2.5% 后，在 **200 步**触发原停止条件；部分 expert 为零负载。N768 完成 500 步。因此二者以及原 D1 500-step pilot 的准确率只可作描述，**不能作为更新预算匹配的质量优劣结论**。原 pilot_summary 中名为 matched-500-update 的参考仅适用于完成 500 步的模型，本报告明确更正其适用范围，原始文件保留。

不开展 E4 正式训练，也未训练 E4 Top-2。原因是塌缩和当前最佳部署路线已明显优于 MoE，而非断言 E4 表达能力不足。后续可独立研究 router 初始化、均衡系数和 warmup，但应新建实验，继续沿用停止条件。

## 7. 本机推理服务

FastAPI HTTP 前端仅监听 `127.0.0.1`，使用本地 tokenizer；通过 JSON stdin/stdout 交给保持原 WFP 网络阻断的独立 GPU worker。单 GPU worker 串行执行，服务负责有界请求队列、动态合批、length buckets 32/64/128、最大 Batch 32、0/2 ms 等待上限；包含 422/429/503/504、health/metrics、日志、超时和 EOF 关闭账本。

每个服务启动先预热 B1..32 × T32/64/128 共 96 个 shape，并将首请求/构建成本单独保存。服务测试是 **本机 closed-loop**，并发 1/8/32、每配置 3 轮×1,024 请求；静态 Batch 的 `texts/request` 为 8/32，requests/s 与 texts/s 不混用。各配置使用相同文本索引和随机种子，完整 Validation HTTP 路径准确率如下：

| 调度 | Validation 样本 | Accuracy | 预测分歧 vs 固定 B32/T128 | Max logits error |
| --- | --- | --- | --- | --- |
| direct128 | 6000 | 94.9833% | 1 | 0.023438 |
| direct_bucket | 6000 | 94.9833% | 1 | 0.031250 |
| dynamic128 | 6000 | 95.0000% | 0 | 0.000000 |
| dynamic_bucket | 6000 | 95.0333% | 2 | 0.023438 |
| dynamic_bucket0 | 6000 | 95.0333% | 2 | 0.023438 |


| 调度 | 并发 | texts/request | P50/P95/P99 ms | requests/s | texts/s | 错误率 |
| --- | --- | --- | --- | --- | --- | --- |
| direct128 | 1 | 1 | 3.24/4.25/5.36 | 294.4 | 294.4 | 0.00% |
| direct128 | 1 | 8 | 8.58/10.56/12.11 | 112.4 | 899.1 | 0.00% |
| direct128 | 1 | 32 | 28.23/31.26/32.70 | 34.8 | 1112.0 | 0.00% |
| direct128 | 8 | 1 | 17.93/20.58/23.22 | 437.1 | 437.1 | 0.00% |
| direct128 | 32 | 1 | 72.36/79.63/83.29 | 437.2 | 437.2 | 0.00% |
| direct_bucket | 1 | 1 | 3.18/4.85/5.94 | 290.1 | 290.1 | 0.00% |
| direct_bucket | 1 | 8 | 8.66/12.05/13.66 | 110.3 | 882.3 | 0.00% |
| direct_bucket | 1 | 32 | 28.38/31.55/32.84 | 34.5 | 1103.8 | 0.00% |
| direct_bucket | 8 | 1 | 18.75/22.91/25.71 | 422.7 | 422.7 | 0.00% |
| direct_bucket | 32 | 1 | 77.38/88.21/101.76 | 408.7 | 408.7 | 0.00% |
| dynamic128 | 1 | 1 | 9.68/18.35/21.45 | 87.3 | 87.3 | 0.00% |
| dynamic128 | 8 | 1 | 17.07/26.24/28.66 | 433.8 | 433.8 | 0.00% |
| dynamic128 | 32 | 1 | 29.33/37.07/39.83 | 1053.1 | 1053.1 | 0.00% |
| dynamic_bucket | 1 | 1 | 10.59/19.89/23.74 | 82.9 | 82.9 | 0.00% |
| dynamic_bucket | 8 | 1 | 10.61/18.80/25.17 | 695.5 | 695.5 | 0.00% |
| dynamic_bucket | 32 | 1 | 25.60/36.47/40.37 | 1219.4 | 1219.4 | 0.00% |
| dynamic_bucket0 | 1 | 1 | 3.16/4.78/5.30 | 292.9 | 292.9 | 0.00% |
| dynamic_bucket0 | 8 | 1 | 9.77/15.13/21.40 | 778.3 | 778.3 | 0.00% |
| dynamic_bucket0 | 32 | 1 | 25.28/34.50/40.00 | 1243.7 | 1243.7 | 0.00% |


![服务吞吐与尾延迟](stage2_figures/service_scaling.png)

| 调度 | 并发 | Queue P50 | Model P50 | Tokenizer P50 | H2D P50 | D2H P50 | tokens/text |
| --- | --- | --- | --- | --- | --- | --- | --- |
| direct128 | 1 | 0.051 | 1.677 | 0.239 | 0.109 | 0.102 | 128.00 |
| direct128 | 8 | 14.661 | 1.621 | 0.249 | 0.081 | 0.097 | 128.00 |
| direct128 | 32 | 69.009 | 1.608 | 0.255 | 0.081 | 0.098 | 128.00 |
| direct_bucket | 1 | 0.049 | 1.555 | 0.235 | 0.089 | 0.091 | 72.60 |
| direct_bucket | 8 | 15.292 | 1.374 | 0.260 | 0.082 | 0.088 | 72.60 |
| direct_bucket | 32 | 73.828 | 1.468 | 0.271 | 0.083 | 0.091 | 72.60 |
| dynamic128 | 1 | 5.126 | 1.806 | 0.264 | 0.373 | 0.111 | 128.00 |
| dynamic128 | 8 | 5.928 | 5.283 | 0.879 | 0.384 | 0.131 | 128.00 |
| dynamic128 | 32 | 7.716 | 12.088 | 1.613 | 0.314 | 0.178 | 128.00 |
| dynamic_bucket | 1 | 5.503 | 2.061 | 0.267 | 0.379 | 0.106 | 72.60 |
| dynamic_bucket | 8 | 3.780 | 3.260 | 0.632 | 0.100 | 0.103 | 72.60 |
| dynamic_bucket | 32 | 7.435 | 7.174 | 2.029 | 0.138 | 0.132 | 72.60 |
| dynamic_bucket0 | 1 | 0.056 | 1.579 | 0.242 | 0.089 | 0.092 | 72.60 |
| dynamic_bucket0 | 8 | 2.995 | 3.150 | 0.603 | 0.089 | 0.102 | 72.60 |
| dynamic_bucket0 | 32 | 6.813 | 6.940 | 2.131 | 0.109 | 0.137 | 72.60 |


以上分量单位均为 ms。不同请求可共享同一 GPU Batch；原始 benchmark 按唯一 batch_id 去重累计 model time、H2D/D2H 和执行 token，不能把每个请求的共享 model time 相加作为 GPU 利用率。max_wait 设置的是主动等批的目标截止时间，不是实际墙钟等待的硬保证：线程唤醒、OS 调度和 GPU 积压会另加延迟。2ms 配置在并发1时仍观察到约5ms的 Queue P50；这与线程等待超时后的调度开销相符，但没有用内核调度跟踪单独证实原因。零等待配置消除了这项人为等批。静态 Batch 比较有客户端一次提交多条文本的假设，不能冒充每个请求一条文本的同一体验。

可归因的同引擎并发32对照：只加入动态合批（仍固定T128），吞吐从 437.2 提高到 1053.1 texts/s；同样2ms等待下再加入长度分桶，达到 1219.4 texts/s，执行token从128降到 72.60/text。零等待与2ms分桶方案的吞吐均值差距仅约 1.99%，不宣称统计显著；选择规则是验证合格后并发32均值吞吐最大，并另外报告单请求取舍。三轮范围保存在CSV/JSON。各模式依次启动，模式内轮换并发顺序，未做跨模式随机交错，笔记本变频和时间漂移仍是限制。

GPU 利用率和显存由外部 nvidia-smi 每 2 秒采样，逐配置观测值与样本数见 service CSV/JSON；短 cell 的采样稀疏，不能据此给出精确 kernel utilization。该服务具备可复现部署实验所需的基本工程能力，未验证认证、多机、长期运行、开放流量或生产 SLA。

交付前另用冻结后的 `scripts/serve_stage2.ps1` 实际启动服务，完成256次本机请求、零错误，并验证限时自动关闭和账本释放；该启动检查不加入正式性能统计。客户端参数校验失败和早期短时服务到期后的连接失败日志也保留，没有重跑Test或修改模型。

## 8. 冻结后的独立 Test

冻结文件为 `outputs/stage2_20261207/final_configuration_freeze.json`，包含权重、ONNX、代码 hash、选定服务模式及所有 Test 对照。读取 Test 前写入独占启动标记；本轮只有一次 Test 评测，结果后不重新选择超参数。

| 冻结配置 | Test Accuracy | Macro-F1 | 样本数 |
| --- | --- | --- | --- |
| D1:cuda_graph:bf16 | 94.7632% | 0.947610 | 7600 |
| N1:cuda_graph:bf16 | 94.6184% | 0.946175 | 7600 |
| A:packed_eager:bf16 | 94.7895% | 0.947862 | 7600 |
| D1:tensorrt_rtx:fp16 | 94.7368% | 0.947347 | 7600 |
| N1:tensorrt_rtx:fp16 | 94.6316% | 0.946306 | 7600 |
| A:cuda_graph:bf16 | 94.7895% | 0.947862 | 7600 |
| N1:tensorrt_rtx:fp16:bucketed | 94.6447% | 0.946439 | 7600 |


以下仅分析该次评测保存的logits，没有重新读取Test数据或重新选择配置；跨精度行不是同精度数值门槛。MoE的Test logits逐位相等也不能代替路由轨迹检查，本轮严格路由检查覆盖的是Validation与实际测速输入。

| Test 比较 | 口径 | 预测分歧 | Max logits error | Logits 逐位相等 | 同精度 tolerance |
| --- | --- | --- | --- | --- | --- |
| A:cuda_graph:bf16 vs A:packed_eager:bf16 | same_precision | 0 | 0.000000 | True | True |
| D1:tensorrt_rtx:fp16 vs D1:cuda_graph:bf16 | cross_precision | 4 | 0.108398 | False | None |
| N1:tensorrt_rtx:fp16 vs N1:cuda_graph:bf16 | cross_precision | 3 | 0.075684 | False | None |
| N1:tensorrt_rtx:fp16:bucketed vs N1:tensorrt_rtx:fp16 | padding_shape | 1 | 0.058594 | False | False |


冻结的分桶方案在独立Test上有 **2 条样本、3 个logits** 超出原FP16容差（共7,600条、30,400个logits），最大绝对误差 0.058594；与固定长度方案有 1 条预测分歧。准确率门槛通过不等于数值门槛通过。因此分桶服务仍是候选，不能宣称所有输入均通过数值合同。保留冻结配置与失败结果，没有据此修改长度、精度、引擎或重选模型。后续若继续排查，应预先定义独立验证数据和数值评估流程。

逐类 precision/recall、混淆矩阵和 Macro-F1 在结果 JSON。单 seed、同一台笔记本、单数据集的结论不能直接外推为跨硬件/跨任务优势；验证集小幅准确率差异也不能当作统计显著提升。

## 9. 兼容性、失败记录与未完成事项

| 路线 | 实际状态 | 原因／限制 |
| --- | --- | --- |
| TensorRT-RTX FP16 | 已运行、全验证、正式测速与服务 | Windows/SM120 可用；具体 CUDA DLL/版本见环境文档 |
| ONNX Runtime CUDA | 已运行并核实 GPU placement | FP16 比候选慢；INT8 CPU fallback 淘汰 |
| torch.compile | 已运行 fullgraph/固定 shape | 比最佳图执行与 TRT 慢；没有宣称动态 MoE 编译成功 |
| CUDA Graph | Dense/Narrow/MoE 均实际运行 | MoE B1 原路由门槛失败，固定 shape 需各自图 |
| vLLM Serving | 未运行；有 local direct-CLS adapter 与 CPU tests | Windows 原生官方不支持，WSL 列表被权限拒绝；未绕过 |
| Triton Windows | 实际 GPU kernels 与 grouped dispatch | TinyCC DLL relocation 失败，隔离 LLVM-MinGW 修复 |
| FlashInfer/CUTLASS/CuTe | 调研，未运行 | 平台/语义/成本不适合作为本轮首选 |
| INT8 | 实际校准、转换与 GPU 验证；未选 | 准确率 93.5167%，超门槛 |
| E4 formal / HDC 融合 | 未做 | E4 collapse；当前证据更支持 Narrow 工业推理路线 |

没有改动安全审批或放行未知遥测。管理员配置的专用 Python 网络阻断继续生效；普通 HTTP 前端仅使用 loopback。此前未知遥测拒绝没有足够日志确定目标/载荷，本轮不能声称已找出那个历史外联组件。官方 opt-out、本地缓存、独立进程隔离和实际离线运行解决了当前可执行性。

## 10. 预算、复现与下一步

上一阶段 3 小时 32 分 44 秒；本阶段实际累计 **1 小时 8 分 11 秒**；总计 **4 小时 40 分 55 秒**；六小时预算剩余 **1 小时 19 分 5 秒**。失败、构建、warmup、服务 worker 空闲等 GPU 作业生命周期均按原账本保守计费，没有重置预算或购买算力。CPU 调研/转换不计 GPU 作业时间。

工程提交：`46ebebb`（引擎、MoE kernel、服务、测试及隔离环境），`80ec538`（真实服务验证与客户端修复），`e2c5a76`（重复评测、有界服务及配置冻结），`5b04990`（启动和输入形状说明，也是冻结时commit）。报告提交见 `git log`。本报告及 CSV/JSON/图表入 Git，原始每次运行的 identity、hash、latencies、checkpoint、日志留在本工作目录 `outputs/stage2_20261207`，历史实验未覆盖。

复现入口见 [操作说明](stage2_reproduction_20261207.md)、[环境说明](stage2_environment_20261207.md)、[服务说明](../serving_stage2/README.md)。离线安装缓存的复建脚本已做静态/元数据检查，未宣称在全新系统完成重新安装验证。

CPU验证共40项：MoE kernel合约、调度/HTTP、worker截止时间、vLLM adapter合约32项，加INT8图折叠与等价性8项；实际GPU正确性和HTTP全Validation验证另行记录。保护的原六个训练/模型源文件相对上一阶段提交无改动。

建议优先保留 N1 + TensorRT-RTX + 本机批处理服务作为部署成果；MoE 作为独立的 GPU 执行研究成果。下一步若研究 HDC，先做 Early Exit + Narrow，并把端到端调度及动态 batch compaction 的成本纳入；不要直接叠加 Attention Routing。只有 MoE 的质量、同路由门槛及相对强引擎基线的收益进一步成立，才投入 Early Exit + MoE。vLLM 的下一条件是用户环境能正常访问获准的 Linux/WSL 与 GPU，届时使用已交付 adapter 验证，不能把当前准备工作写成部署成功。
