# 第二阶段复现与资产入口

所有命令在本机普通 PowerShell 中运行，工作目录与 Python 路径使用变量，避免复制时漏掉分隔符。GPU 任务必须串行；不要在别的项目同时训练或测速。旧 checkpoint、结果和原六小时账本不删除、不重置。复跑会继续消耗原预算，预算不足时停止，不购买算力。

```powershell
Set-Location -LiteralPath 'C:/Msc_DSML/NLP/hdc-moe-20261205'
$gpuPython = 'C:/Msc_DSML/NLP/hdc-moe-20261205/outputs/moe_agnews_20261205/process_runtime/python.exe'
$frontPython = 'C:/Msc_DSML/NLP/hdc-latency-20261108/.venv/Scripts/python.exe'
```

GPU 入口继续核验原隔离设置、有效的管理员回执、二进制与训练源码 hash、以及预算和活动任务锁。现有回执过期时由本机管理员运行既有 `moe_network_setup.py install`，普通训练进程不提权、不修改防火墙、不放行未知通信。不能直接调用模型脚本跳过入口。回执已经有效时无需重复安装。

## 环境与 CPU 检查

新包只在 `outputs/stage2_20261207/packages`、`trt_packages` 与 `toolchains`，未替换原训练环境。固定版本和官方文件哈希校验见 `scripts/setup_stage2.ps1`、`requirements-stage2.txt` 与环境文档。

```powershell
& './scripts/setup_stage2.ps1' -VerifyOnly -Offline
& $gpuPython -X utf8 -m benchmarks.stage2_entry cpu unittest tests.test_stage2_moe_kernels tests.test_stage2_serving tests.test_stage2_worker_deadline vllm_stage2.test_contract
& $gpuPython -X utf8 -m benchmarks.stage2_entry cpu benchmarks.stage2_quantization --self-test
```

当前隔离包最初由 uv 安装；setup 脚本的独立 wheel/metadata 缓存只有运行一次该脚本后才完整。`VerifyOnly -Offline` 缓存缺失会明确失败，不会暗中访问网络。未宣称全新机器安装已经验证。LLVM-MinGW 是可移除的工作目录内工具链，不改系统 CUDA、ASLR 或 PATH。

## 权重和转换

- 原正式权重：`outputs/moe_agnews_20261205/selected/{D1,N1,A}/best.pt`。
- ONNX/引擎：`outputs/stage2_20261207/artifacts/{D1,N1}`。
- D1 direct-CLS HF 格式：`artifacts/D1/hf_direct_cls`。N1 不伪装成标准统一 intermediate_size 的 Hugging Face BERT。
- 原始训练配置：`configs/moe_agnews_20261205.json`；第二阶段：`configs/stage2_20261207.json`。

```powershell
& $gpuPython -X utf8 -m benchmarks.stage2_entry cpu benchmarks.stage2_export --phase export --variants D1 N1
```

INT8 和 BF16 转换命令拒绝覆盖已有产物；需要复做时使用独立输出目录或新版本实验，不删除旧数据。原始 INT8、INT32 DQ 常量折叠后产物及 CPU parity 均保留，INT8 未被选为部署模型。

## 正式模型性能与 MoE 检查

```powershell
& $gpuPython -X utf8 -m benchmarks.stage2_entry gpu benchmarks.stage2_engines --phase confirm --cases D1:cuda_graph:bf16 N1:cuda_graph:bf16 A:packed_eager:bf16 A:cuda_graph:bf16 D1:cuda_graph:fp16 N1:cuda_graph:fp16 D1:tensorrt_rtx:fp16 N1:tensorrt_rtx:fp16
& $gpuPython -X utf8 -m benchmarks.stage2_entry gpu benchmarks.stage2_moe_full --phase benchmark --tile 64 128 32
```

`confirm` 是五轮×1,000次，包含 B1/8/32；每次运行创建新时间戳目录。完整 6,000 条质量验证按源码、权重、精度和 ONNX hash 缓存复用；计时始终重新运行。`latest` 是指向最新结果的摘要副本，历史 run 目录全部保留。运行会花费数十分钟，不属于 CPU 检查。

微基准命令 `benchmarks.stage2_micro --phase matrix` 或 `--phase tune`。它们使用真实 layer-7 输入，E4 部分仅为执行形状实验。E4 配对 pilot 在 `outputs/stage2_20261207/e4_pilot`；E4 200 步触发原负载早停，N768 500 步完成。不要把已有 pilot 重复训练一遍，也不能把600秒子预算重置再尝试。

## 本机服务和压力测试

服务前端不加载 ML 模型，只能使用 loopback；GPU worker 的原网络阻断保持启用。单独启动服务的 CLI 与 JSON worker command 示例见 `serving_stage2/README.md`。`/health` 是存活检查，首请求预热完成后才测延迟。

按已冻结配置启动一次受时限约束的服务，无需手动编辑长路径：

```powershell
& './scripts/serve_stage2.ps1' -DurationSeconds 600
```

启动器校验冻结文件、剩余预算和活动 GPU 锁，创建独立日志目录；默认仅运行十分钟，正常退出后自动结算。GPU worker 的 stdin 空闲等待也有截止时间，不能靠没有请求让预算无限延长。

自动顺序对照入口：

```powershell
& $gpuPython -X utf8 -m benchmarks.stage2_entry cpu serving_stage2.make_corpus --samples 6000 --output 'outputs/stage2_20261207/service_full_validation'
& $frontPython -I -S 'serving_stage2/entry.py' experiment --requests 1024 --rounds 3 --modes direct128 direct_bucket dynamic128 dynamic_bucket dynamic_bucket0 --qualification-corpus 'outputs/stage2_20261207/service_full_validation/service_corpus.jsonl'
```

首行仅用于尚未创建完整服务语料的独立复现；已存在时直接复用，脚本会拒绝覆盖原文件。

该命令依次启动并关闭服务，不同时保留多个 GPU worker；每次服务均有600秒上限和停止文件，结束通过 stdin EOF 保存预算。端口只绑定 `127.0.0.1:8765`。不要改为 `0.0.0.0` 或公开端口。

- `direct128`：请求自己构成 Batch，长度128；支持单文本及静态8/32文本请求。
- `direct_bucket`：同上，按本请求最大长度选择32/64/128。
- `dynamic128`：跨请求合批，最长等待2ms，不缩短长度。
- `dynamic_bucket`：2ms合批，同一长度桶合并。
- `dynamic_bucket0`：长度分桶，主动等待0ms；仍可合并已经排队的请求。

各 cell 记录请求数、文本数、错误率、E2E 分位数、queue、tokenizer、model、H2D/D2H，且以 batch_id 去重统计共享模型时间。模型加载、所有96个shape预热和首次请求另存 `startup.json`。全部服务都先通过完整 Validation HTTP 检查；正式性能数据来自固定的256条分层 Validation 文本重复抽样，不能称独立1,024条自然请求。

## 冻结、Test 与结果

最终选择及 hash 在 `outputs/stage2_20261207/final_configuration_freeze.json`。`test_evaluation_started.json` 与 `heldout_test_final.json` 证明一次 Test 评测。Test 命令有独占标记，**不可作为普通复现测速反复执行**。若将来需要新的研究版本，应先锁定新的 validation 方案，并明确承认已有 Test 已被观察，不能当作未见过的数据。

CPU 重新生成图表和汇总（不重新读取 Test 数据集，只读取已保存结果）：

```powershell
& $gpuPython -X utf8 -m benchmarks.stage2_entry cpu benchmarks.stage2_report
```

最终资产：

- `docs/stage2_results_20261207.md`：完整报告。
- `docs/stage2_results_20261207.json`：指标、门槛、精度、原始路径、预算。
- `docs/stage2_engine_results_20261207.csv`、`stage2_service_results_20261207.csv`：表格。
- `docs/stage2_figures/`：可单独引用的 PNG 图。
- `docs/stage2_interview_evidence_20261207.md`：真实成果与限制，未改简历。
- `docs/stage2_environment_20261207.md`、`stage2_kernel_feasibility_20261207.md`、`stage2_vllm_compatibility_20261207.md`：技术选型及兼容性。
- `vllm_stage2/`：尚未通过真实 Linux/GPU 服务验证的 adapter、client、launch 与 CPU 合约测试。

vLLM 的继续条件是本机获准的 Linux/WSL GPU 环境可访问。现有 `wsl --list --quiet` 返回 `Wsl/E_ACCESSDENIED`，本轮不改变系统权限、不强装环境。普通用户自行确认 `wsl --list --verbose` 可正常执行后，再按 vLLM 文档建立新的隔离 Linux 环境；当前 Windows WFP 不能自动代替 Linux 网络隔离。
