# 第二阶段环境与复现记录

核查日期：2026-12-07，上海时间。本文件记录本机已经执行的环境工作；最终模型质量、性能和预算以第二阶段原始结果及汇总报告为准。安装脚本已经完成语法检查，但没有在正在运行的 GPU 作业期间重新执行安装。

## 1. 隔离原则与基础环境

项目目录为 `C:/Msc_DSML/NLP/hdc-moe-20261205`，沿用 `codex/hdc-moe-20261205`。第一阶段训练权重、训练源文件和原始结果保留；第二阶段没有升级原训练虚拟环境。

| 项目 | 本机状态 |
| --- | --- |
| GPU | NVIDIA GeForce RTX 5050 Laptop GPU，8 GB，SM 12.0 |
| 驱动 | 610.74 |
| 操作系统 | Windows 原生，WDDM |
| Python | 3.13.11，原始 CPython 来自本机 Miniconda |
| PyTorch | 2.10.0+cu128 |
| Transformers / NumPy | 4.57.6 / 2.2.6 |
| 原训练环境 | `C:/Msc_DSML/NLP/hdc-latency-20261108/.venv`，保持原样 |
| GPU 专用解释器 | `outputs/moe_agnews_20261205/process_runtime/python.exe` |
| 新 Python 包 | `outputs/stage2_20261207/packages` 与 `trt_packages` |
| 编译器与缓存 | `outputs/stage2_20261207/toolchains`、`uv_cache`、`triton_cache`、`inductor_cache`、`cuda_cache` |
| GPU 预算 | 继续写入原 `outputs/moe_agnews_20261205/gpu_budget.json`，上限仍为 21,600 秒 |

新增包仅由第二阶段启动器插入当前 Python 进程的搜索路径。原解释器的 `python313._pth`、原训练环境和系统 PATH 不被改写。Triton 所需的 CPython `include`、`libs` 从相同原始解释器复制到专用运行目录；已有文件必须 SHA256 相同，不能覆盖不同文件。

## 2. 实际可用性

| 技术 | 已验证情况 | 范围或限制 |
| --- | --- | --- |
| ONNX Runtime CUDA 1.23.2 | CUDA EP 成功加载，N1 FP16 完成 6,000 条 Validation 评估 | 使用 CUDA 12.x 构建、PyTorch 的 CUDA/cuDNN DLL、GPU I/O Binding；分配记录证明没有把浮点模型计算静默退回 CPU |
| TensorRT-RTX 1.7.1.116 CUDA 12 | Python bindings 和 libraries 成功导入、构建引擎并运行 N1 FP16 | 当前主机未安装完整系统 CUDA Toolkit；本项目所需的导入、构建和执行实测可复用 torch cu128 DLL。这是本机实测，不是对所有 CUDA 12.8 环境的官方兼容承诺 |
| Triton Windows 3.6.0.post26 | 修复本机 C 编译工具链后，GPU FFN microbenchmark 已运行 | 自定义适配器使用成熟上游 Triton MoE 内核逻辑；不等同于安装并运行完整 vLLM Fused MoE |
| CUDA Graph | 第一阶段 Dense/Narrow 已验证；第二阶段重新在同一口径下比较 | 捕获、首次执行和稳定态推理分开计时 |
| torch.compile | 提供隔离后端与编译环境 | 是否通过整模型正确性与性能门槛，以第二阶段对应结果为准；编译器就绪不等于模型编译验证成功 |
| vLLM GPU Serving | 尚未部署 | 官方 GPU 路线需要 Linux/WSL；本机 `wsl --list --quiet` 返回 `Wsl/E_ACCESSDENIED`。保留适配器及复现条件，没有安装系统 WSL，也没有把 BERT 分类描述为生成推理 |
| FlashInfer | 未在本机运行 | 官方 Linux 路线及模型算子语义仍有约束，不能列为已验证技术成果 |

对应已执行证据：

- 引擎修复后：`outputs/stage2_20261207/runs/20261207T081406956631Z_engines_probe`，包含 ORT CUDA 与 TensorRT-RTX 的 N1 FP16 验证结果。
- Triton 首个成功 GPU probe：`outputs/stage2_20261207/runs/20261207T081611867475Z_moe_micro_probe`。
- E2/E4 microbenchmark：`outputs/stage2_20261207/runs/20261207T081747935913Z_moe_micro_matrix`。
- CPU 工具链验证：`outputs/stage2_20261207/toolchain_probe/20261207T081435894730Z/result.json`。

## 3. 固定依赖与下载来源

| 隔离目录 | 固定包版本 |
| --- | --- |
| `packages` | `onnx==1.19.1`、`onnxruntime-gpu==1.23.2`、`triton-windows==3.6.0.post26` |
| `packages` | `fastapi==0.115.12`、`uvicorn==0.34.3`、`starlette==0.46.2` |
| `packages` | `ml-dtypes==0.5.4`、`coloredlogs==15.0.1`、`humanfriendly==10.0`、`flatbuffers==25.12.19`、`protobuf==6.33.0` |
| `trt_packages` | `tensorrt-rtx-cu12-bindings==1.7.1.116`、`tensorrt-rtx-cu12-libs==1.7.1.116` |

这些包有意采用 `--no-deps` 安装，复用本地已验证的基础依赖，不自动更新 torch。复用版本包括 Pydantic 2.12.4、pydantic_core 2.41.5、typing_extensions 4.15.0、AnyIO 4.12.1、Click 8.3.1、h11 0.16.0、HTTPX 0.28.1、tokenizers 0.22.2、safetensors 0.7.0、huggingface_hub 0.36.0、SymPy 1.14.0、packaging 26.0。此脚本面向已有项目环境，不承诺在一个空 Python 环境中独立安装全部依赖。

Python 包来自 PyPI 的版本元数据 `https://pypi.org/pypi/<name>/<version>/json`，wheel 来自 `https://files.pythonhosted.org/`。复现脚本先筛选 CPython 3.13 / Windows x64 wheel，按元数据中的 SHA256 校验，再通过本地 wheel、`uv --no-config pip install --target ... --no-deps --no-index` 安装。这样不触发依赖构建脚本，也不使用隐含的用户 index 配置。

下载只涉及公开软件包名称、版本和普通 HTTP 请求元数据，不读取或上传训练样本、请求文本、checkpoint 或其他实验文件。安装过程与 GPU 实验分离；模型加载和评测继续使用本地资产。

## 4. Triton 编译器故障与解决方式

该 Triton Windows wheel 已包含 `ptxas.exe`、CUDA headers、`cuda.lib` 和 TinyCC。使用 `--target` 安装后，它按常规 `site-packages` 自动寻找工具链会失败，因此启动器只在当前进程配置：

- `CUDA_PATH=.../packages/triton/backends/nvidia`。
- `CC=.../toolchains/llvm-mingw-20261202-ucrt-x86_64/bin/clang.exe`。
- 把同一编译器的 `bin` 目录加到当前进程 PATH，供 Clang 查找 LLD。
- 所有编译缓存固定在本项目输出目录中。

最初 bundled TinyCC 的 `CreateProcess` 返回 WinError 623（`ERROR_ILLEGAL_DLL_RELOCATION`）；失败发生在编译器启动阶段，尚未执行 GPU kernel。没有修改 TinyCC 二进制、ASLR、DLL 安全设置或系统编译器。

解决方式是增加独立便携工具链 **LLVM-MinGW 20261202 / Clang 23.1.7 UCRT x86_64**：

| 文件 | 下载与校验 |
| --- | --- |
| 发布页 | <https://github.com/mstorsjo/llvm-mingw/releases/tag/20261202> |
| 官方 ZIP | <https://github.com/mstorsjo/llvm-mingw/releases/download/20261202/llvm-mingw-20261202-ucrt-x86_64.zip> |
| ZIP 大小 | 190,692,164 bytes |
| ZIP SHA256 | `89853ceeae5863c9e69b13576d0da910b586aff5b250a3a4c2951cd71b497158` |
| `clang.exe` SHA256 | `52d71f40514a420c7f3aca15cd8ab9e3f61a31e7b942e82fcf0378fa1d3dea58` |

独立 CPU 探测成功编译并加载一个返回 42 的 CPython C 扩展，以及 Triton 的 `cuda_utils` C wrapper。该探测不导入 torch/triton，不调用 GPU 函数。随后由主实验进程验证了 GPU FFN microbenchmark。仅 C 扩展编译成功不能作为整模型 GPU 正确性的证据。

## 5. 复现命令

在项目根目录使用**普通用户** PowerShell，且确保没有本项目 GPU 作业正在运行。首先检查当前 PowerShell 已继承此前设置的 `POWERSHELL_TELEMETRY_OPTOUT=1`。不通过该脚本修改全局环境或安全机制。

```powershell
& './scripts/setup_stage2.ps1'
```

脚本下载并校验固定 wheel、安装到隔离目标、复制匹配的 CPython 开发文件，校验并解压便携编译器。它不会提权、修改防火墙、清除安全标记、替换 Python 或开始训练。已有文件或包版本不匹配时停止并保留原文件。每次成功写入独立的 `outputs/stage2_20261207/setup_receipts/*.json`。

运行过此复现脚本、wheel 与元数据缓存齐全后，可选择：

```powershell
& './scripts/setup_stage2.ps1' -Offline
& './scripts/setup_stage2.ps1' -VerifyOnly -Offline
```

`-Offline` 只使用此前保存并校验的下载；`-VerifyOnly` 不安装或复制文件。两者缺少必要缓存时会明确报错，不能把缺失资产当作验证成功。`-SkipToolchain` 仅用于不计划运行 Triton/compile 的环境。

独立 CPU 工具链检查已整理为受版本控制的脚本：

```powershell
& './outputs/moe_agnews_20261205/process_runtime/python.exe' -X utf8 './scripts/toolchain_probe.py'
```

第二阶段 GPU 命令继续经过 `benchmarks.stage2_entry gpu ...` 和原有隔离验证，全部记入原六小时总预算。隔离回执的既有 12 小时有效期保持不变。若过期，只按项目原有管理员安装流程重新验证；安装依赖脚本不会跳过这一检查。

## 6. 已修复的后端适配问题

ORT 首次 GPU 试验出现输出错误，是因为 CUDA 默认 stream 的指针为 0，ORT 实际选项显示 `has_user_compute_stream=0`；此时关闭执行后同步，会使 ORT 的内部 stream 与 PyTorch 读取输出发生竞争。修复后使用明确的非零 stream，建立输入生产者、ORT 和输出消费者间的事件顺序，并记录实际 provider 选项。仅确认实际 handle 一致后才启用异步；否则使用保守同步。首次错误结果被保留并排除，不属于有效模型质量结果。

TensorRT-RTX 1.7 的 `IOptimizationProfile.set_shape()` 成功时返回 `None`，旧适配器按布尔值判断产生误报。现改为只把显式 `False` 视为失败，回读 min/opt/max，并校验 profile。其他形状、地址、enqueue 方法也按其实际返回约定处理。

GPU 内存报告必须注明口径：torch allocator 不包含 ORT/TensorRT 独立分配；比较这些引擎时应结合设备级显存采样，不能把 `torch.cuda.max_memory_allocated()` 直接当作进程总显存。

## 7. 官方参考

- [ONNX Runtime CUDA EP 与 DLL 预加载](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)
- [TensorRT-RTX Python 安装](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/installing-tensorrt-rtx/installing.html)
- [TensorRT-RTX Python API](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/inference-library/python-api-docs.html)
- [Triton Windows README](https://github.com/triton-lang/triton-windows/blob/readme/README.md)
- [LLVM-MinGW 20261202 README](https://github.com/mstorsjo/llvm-mingw/blob/20261202/README.md)
- [vLLM GPU 安装限制](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/)
