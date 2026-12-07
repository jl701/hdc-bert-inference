# 第二阶段：Sparse MoE 算子兼容性与适配记录

核查日期：2026-12-07（上海）。本记录区分官方支持、源代码分析、CPU 契约测试和实际 GPU 证据；尚未运行的后端不能写成项目成果。GPU 测量由主执行任务串行完成并记入原预算。

## 1. 必须保持的现有模型语义

已读 `models/fixed_budget_moe.py`、`models/moe_bert.py`、`benchmarks/moe_dispatch.py`、`benchmarks/moe_inference_dispatch.py`。每个 Token：

$$
p=\operatorname{softmax}(W_r x+b_r)\quad\text{(FP32)},\qquad e=\operatorname{argmax}(p)
$$

$$
y=s\bigl[(E p_e) W_{2,e}\operatorname{GELU}(W_{1,e}x+b_{1,e})\bigr]+b_2.
$$

GELU 使用 PyTorch 的 exact/erf 版本。Top-1 概率不重新归一化为 1。输入 bias 按专家存储；输出 bias 全层共享，必须在加权、scale 之后只加一次。原有 residual、dropout、LayerNorm 留在 BudgetLayer，不能移入专家。当前推理为 `compute_all`，PAD Token 也参与 FFN 和专家调度；删除 PAD 带来的收益必须单列。

BF16 的运算边界同样重要：当前先把第二个 GEMM 结果舍入为 BF16，再把 gate 转为 BF16 后相乘。官方 Fused MoE 通常在 FP32 累加器上直接乘 gate 后才舍入，数学上相同但浮点实现不同，可能改变后层的 Top-1 路由。

## 2. 官方兼容性核查

| 候选 | 当前官方证据 | 对本项目的判断 |
| --- | --- | --- |
| vLLM Fused MoE | 官方 GPU 安装页仍要求 Linux，原生 Windows 不受支持；提供 WSL 与社区 fork 提示。激活源代码有 `GELU_NO_MUL`，调用 `F.gelu`；Triton GEMM 支持专家输入 bias。 | Linux 中可研究，但不能因 API 存在就宣称当前 Windows 已运行。独立复用纯 Triton 核心比迁移整个模型更小。 |
| Triton Windows | 官方项目仓库 Windows fork 支持 RTX 50xx/SM120；PyTorch 2.10 对应 Triton 3.6；Blackwell 要求 CUDA 至少 12.8。wheel 已带最小 CUDA 工具链与 TinyCC。 | 当前 PyTorch 2.10+cu128 最值得先验证的原生 Windows 路线；使用隔离的 3.6 wheel，不能追最新版本破坏旧环境。 |
| FlashInfer | 安装页明确 Linux only；当前某些 SM120 路径包含 BF16，但各后端的激活、bias、量化支持不同。 | 不是原生 Windows 的直接替换项。SM120 `b12x_fused_moe` 的公开激活列表不包含本项目 exact 非门控 GELU；不能改成 GeGLU/SwiGLU 后仍称同权重后端优化。 |
| FlashInfer cuDNN Frost | 文档列出 SM120 BF16 路径和预先计算的路由，指定接口的 bias 支持仍有限；不能从 GPU 名称推断语义匹配。 | 未完成安装与实际适配，不列为成果；若后续 Linux 可用，逐项检验输入 bias 和输出舍入。 |
| CUTLASS / CuTe DSL | 4.9 官方 quickstart 已支持 Windows x86_64，Python 3.10–3.14；工具链对应 CUDA 12.9/13.4，SM120 与 SM100 不等价。 | 不应笼统写成“Windows 不支持”。但环境新增成本和算子适配成本高于当前 Triton 最小路径，保留为下一候选。 |
| PyTorch `_grouped_mm` | 第一阶段本地 trace 与 2.10 源码核实：本机走回退路径，读取 CPU offsets 后执行多个 mm。 | 已完成的失败对照，不重复大量测量；只有查到实际新设备快速路径才能称“原生 Grouped GEMM”。 |

参考来源（均为官方项目/文档）：

- [vLLM GPU installation](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/)
- [vLLM activation source](https://docs.vllm.ai/en/stable/api/vllm/model_executor/layers/fused_moe/activation/)
- [Triton Windows README](https://github.com/triton-lang/triton-windows/blob/readme/README.md)
- [FlashInfer installation](https://docs.flashinfer.ai/installation.html)
- [FlashInfer Fused MoE API](https://docs.flashinfer.ai/api/fused_moe.html)
- [CuTe DSL quickstart](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/quick_start.html)
- [Triton grouped GEMM tutorial](https://triton-lang.org/main/getting-started/tutorials/08-grouped-gemm.html)

## 3. 实际新增的适配代码

新增 `benchmarks/stage2_moe_kernels.py`，不修改冻结的模型/训练文件。

来源与许可：

- vLLM v0.10.0 [moe_align_block_size.py](https://github.com/vllm-project/vllm/blob/v0.10.0/vllm/model_executor/layers/fused_moe/moe_align_block_size.py)，Git blob `2c9ad509fa98e6f3c7e343e88d287681e514d3a5`。
- vLLM v0.11.1 [fused_moe.py](https://github.com/vllm-project/vllm/blob/v0.11.1/vllm/model_executor/layers/fused_moe/fused_moe.py)，Git blob `2e042d85fcfcf051ec97717fece7f843a03c1008`。
- 上游四阶段 Triton 对齐实现注明参考 SGLang commit `ba5112ff691d791a9e38c6c71f59324a5fcb49d0`。
- 保留 Apache-2.0 标识、贡献者版权和完整许可 `third_party/licenses/vllm_APACHE_2_0.txt`。v0.11.1 根目录未列 NOTICE 文件。

这是一份**基于 vLLM 源代码的适配实现**，不是直接调用安装好的、未经修改的 vLLM FusedMoE。修改范围：

1. 保留上游四阶段纯 Triton block alignment，供对照；无 C++ vLLM 扩展依赖。
2. 对 E2/E4 增加两阶段向量化 counts/prefix-scan packing，避免上游小专家数时每个 program 的长串行循环。
3. 从非量化 grouped GEMM 路径删去量化、expert parallel 和 fused gate；直接按 GPU plan 读对应专家矩阵，scatter 到原 Token 顺序。
4. 上投影 GEMM 内加输入 bias，输出舍入；保留独立 PyTorch exact GELU；下投影先舍入，再在 PyTorch 中按原顺序乘 gate。
5. 原 `SparseFFN` 继续负责 FP32 router、外部 scale 和共享输出 bias；原层负责 residual/LayerNorm。
6. 仅支持 BF16/FP16、E2/E4、Top-1、最多 16384 个 Token、H/W 为 64 的倍数。没有训练 backward，也没有伪装成 Top-2 支持。

每次调用都使用实时 ids 和 gates。counts、offsets、排序索引、实际 padded count 留在 GPU；设备端跳过超过 padded count 的 tile。每个合法 Token 恰好属于一个专家，不使用 capacity clipping，因此最坏全负载单专家也不丢 Token。固定大小缓冲区用最坏的 block-padding 上界分配，而不是计算全部专家。

API：

```python
from benchmarks.stage2_moe_kernels import dispatch_top1, executed_ffn_flops

# 必须处于 inference_mode/no_grad；ids 为原 router 的合法 Top-1 索引。
y, plan = dispatch_top1(x, ids, gates, w1, b1, w2, return_plan=True)
# y 不含原模型外面的 scale、b2；计时外再读取统计。
stats = executed_ffn_flops(plan.counts.cpu(), hidden=768, width=w1.shape[1])
```

完整模型适配：调用 `install_triton_dispatch()`，再设置 `model.set_backend("triton_top1")`。对照名称 `triton_vllm_align` 使用原四阶段对齐。加载/编译/首次 warmup 应在 CUDA Graph capture 前完成；Graph 兼容性仍须实际运行验证。

即使保持了舍入边界，GEMM 的累加顺序仍可能不同于 cuBLAS。不得提前承诺逐位相同或放宽后层路由门槛；出现路由差异则列为诊断后端，不能进入同路由主性能结论。

## 4. FLOPs 与容量统计

上/下两个矩阵乘法，MAC=2：

- 稀疏逻辑矩阵 FLOPs：`4 * H * W * sum(n_e)`。
- block-padding 执行矩阵 FLOPs：`4 * H * W * sum(ceil(n_e / BM) * BM)`。
- 两者差值独立记为 expert padding，不归因于序列 Padding。
- Router 的 FP32 GEMM 另计 `2 * N * H * E`；bias、GELU、索引、数据搬运不算矩阵 FLOPs，但纳入延迟。

默认 BM=16。例如 N=128：

| 专家负载 | 有效分配行 | 执行补齐行 |
| --- | ---: | ---: |
| E2: 64/64 | 128 | 128 |
| E2: 127/1 | 128 | 144 |
| E4: 32/32/32/32 | 128 | 128 |
| E4: 125/1/1/1 | 128 | 176 |

当所有 Token 分到一个专家时只计算该专家的实际 block；空专家不执行 GEMM。不要使用“每个专家固定容量=N”的 BMM 作为稀疏算力降低证据：这会使总 FFN 矩阵工作量回到 Dense 水平。它最多能用于分析消除 launch/sync 的价值。

## 5. CPU 检查与待运行 GPU 检查

`tests/test_stage2_moe_kernels.py` 的 6 项 CPU 测试通过（0.088 s），运行时设置 `CUDA_VISIBLE_DEVICES=-1`，显式断言 CUDA 不可见且未初始化：

- CPU oracle 与冻结 loop 的 FP32/BF16 结果逐位一致。
- 所有 Token 分到同一个专家，其他专家为空时不丢失输出。
- E*p 不被归一化，输出共享 bias 不被 gate 加权。
- 拒绝 Top-2 与 CPU oracle 非法专家 ID。
- CPU alignment 覆盖所有 Token、专家内稳定排序、正确 sentinel。
- 有效矩阵 FLOPs 与补齐执行 FLOPs 分开统计。

这些测试验证契约与 CPU 参考，**没有验证 GPU kernel 正确性或性能**。生产 GPU 路径只接受模型 router 生成的合法 ids，不为外部任意 ids 添加同步式范围检查。

建议主执行任务的低成本顺序：

1. 编译 smoke：N=128、E2、BF16，对照原 loop；打印最大误差和预测无关的 FFN 误差。
2. 对齐计划独立检查：E2/E4，N=128/1024/4096，balanced、95% skew、全负载单专家；在计时外检查每个 Token 仅出现一次。
3. 使用真实层输入与实时路由，在 BF16/FP16 分别比较 loop、packed、两种 Triton alignment。保留真实 expert load 和PAD比例。
4. 分开计时 plan、两个 GEMM+GELU、完整 FFN；首次编译不混入稳态延迟。
5. 完整 A 模型逐层路由一致性与 logits 检查；先小集筛查，再对候选做全 Validation；门槛不变。
6. 合格后比较整模型 CUDA Graph 与强 Dense/Narrow Graph。E4 microbenchmark 有收益再考虑 E4 + Narrow768 pilot；不要仅凭新的 API 名称开始正式训练。

## 6. 本机 Triton 工具链定位

主任务安装的隔离 `triton-windows 3.6.0.post26` 已自带以下文件，经只读检查存在：

- `outputs/stage2_20261207/packages/triton/backends/nvidia/bin/ptxas.exe`
- `.../include/cuda.h`
- `.../lib/x64/cuda.lib`
- `outputs/stage2_20261207/packages/triton/runtime/tcc/tcc.exe`

`windows_utils.find_cuda_bundled` 和 `runtime.build.get_cc` 默认按 `sysconfig.platlib` 搜索，隔离的 `--target` 路径不在该位置，会产生“Failed to find CUDA”。这不等于缺少完整 CUDA Toolkit，也不需要先安装 nvcc。使用官方支持的**进程级** `CUDA_PATH` 指向 wheel 的 `backends/nvidia`、`CC` 指向内置 `tcc.exe`，不改系统全局 PATH。

专用 Python runtime 若不含开发文件，可从本机匹配的 Python3.13 安装复制 `include` 与 `libs`；已确认 `C:/Users/10537/miniconda3/include/Python.h` 和 `libs/python313.lib` 存在。此操作和路径/hash由主任务环境记录管理。CPU 编译的 torch.compile 路径可能另需 C++ 工具链，不能把 Triton JIT 的 TinyCC 支持推广到所有编译模式。

## 7. 首次 GPU probe 的宿主编译器阻塞与安全替代

主任务的 `20261207T080702042727Z_moe_micro_probe` 在启动 TinyCC 子进程时失败，原始 `failure.json` 已保留；尚未编译或执行本项目 Triton kernel。异常是 WinError 623 / `ERROR_ILLEGAL_DLL_RELOCATION`，不是 GPU 算子数值错误，也不是缺少 CUDA Toolkit。

只读检查结果：

- PATH 中没有 cl/clang/clang-cl/gcc/cc/vswhere；常见系统与用户 Visual Studio、LLVM、Windows Kits、MSYS2、Conda compiler 目录未找到可用替代编译器。这是有范围的搜索，不宣称扫描了整块硬盘。
- wheel 内 `tcc.exe` 为 x64 PE，ImageBase=0x400000，DllCharacteristics=0，重定位目录大小为0。SHA256：`78dc86cfd8dfb47251a6f7c905a74d61547505c522edbb429c953665d4acb447`。
- 只读系统 ASLR 策略显示 ForceRelocateImages/RequireInfo/BottomUp/HighEntropy 为 NOTSET；尚未确定具体冲突 DLL 或加载机制，不把猜测写成根因。
- 官方问题 #62 处理的是隔离安装目录发现错误；#17 讨论编译器选择。两者不证明解决本次 WinError623。未修改 PE、系统 DLL、ASLR 或其他安全设置，也未盲目重试相同 GPU 作业。

参考：[Microsoft error codes](https://learn.microsoft.com/en-us/windows/win32/debug/system-error-codes--500-999-)；[Triton Windows #62](https://github.com/triton-lang/triton-windows/issues/62)；[Triton Windows #17](https://github.com/triton-lang/triton-windows/issues/17)。

可执行的下一候选为官方项目发行的 **LLVM-MinGW 20261202 / LLVM23.1.7 UCRT x86_64**：

- [正式发行页](https://github.com/mstorsjo/llvm-mingw/releases/tag/20261202)
- [Windows portable ZIP](https://github.com/mstorsjo/llvm-mingw/releases/download/20261202/llvm-mingw-20261202-ucrt-x86_64.zip)
- 压缩包 190,692,164 bytes，约181.9 MiB；GitHub asset SHA256：`89853ceeae5863c9e69b13576d0da910b586aff5b250a3a4c2951cd71b497158`。
- [项目 README](https://github.com/mstorsjo/llvm-mingw/blob/20261202/README.md)说明解压即可使用，包含 Clang/LLD 和 mingw-w64 头文件/库。Windows10已有UCRT；此方式不要求安装 Visual Studio 或修改系统。

本地 Triton `build.py` 接受 `CC=<isolated-toolchain>/bin/clang.exe`，采用 GNU 风格参数并跳过 Windows 的 `-fPIC`。只在实验进程的 PATH 加入工具链 bin，供 Clang 找到配套 LLD/DLL。使用 `clang.exe`，不是需要 MSVC SDK 的 `clang-cl.exe`。

LLVM 官方 [LLD MinGW Driver.cpp](https://github.com/llvm/llvm-project/blob/main/lld/MinGW/Driver.cpp) 的 `searchLibrary` 会查找 `name.lib`，因此 `-lpython313` 与 `-lcuda` 可以使用现有 COFF import libraries，无须改名或伪造库。此处编译的是纯 C Python/CUDA wrapper；不能据此推广为 MSVC/MinGW 的任意 C++ ABI 兼容。

此替代方案随后完成了本机 CPU 验证：`toolchain_probe/20261207T081435894730Z/result.json` 记录两个编译命令均返回0；CPython3.13 扩展可加载并返回42；Triton 原有 `driver.c` 编译为 `cuda_utils.pyd` 后可加载，五个公开方法均存在。没有调用这些设备方法，torch/triton 也均未导入；进程明确设置 `CUDA_VISIBLE_DEVICES=-1` 并启用原有离线 hook。

复现脚本为 `outputs/stage2_20261207/toolchain_probe/probe.py`，证据在同目录带 UTC 时间戳的子目录中，包含完整 argv、源文件/产物 SHA256、stdout/stderr 与耗时。它解决了宿主 C 编译器启动及 Python/CUDA import library 链接阻塞，**并不代表 Triton GPU kernel 已通过**。接下来仍须恢复计入预算的 GPU smoke、实时路由与数值检查。未改 TinyCC PE、系统 DLL 或任何安全保护。
