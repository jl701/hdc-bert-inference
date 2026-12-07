# HDC-BERT：固定参数 Sparse MoE 技术与实验方案

日期：2026-12-05（Asia/Shanghai）

状态：**调查完成，等待方案确认；尚未开发 MoE 模型、训练新模型或建立服务。**

建议首轮只验证：后六层 FFN 的 **2 Experts × 1536，Top-1**，同时运行 Narrow Dense 1536 和等训练预算的 Dense 对照。4 Experts / Top-2 是条件性后续候选，4 Experts / Top-1 是第二档压缩；暂缓 8 Experts。先回答精度问题，再投入完整模型推理优化，最后决定是否融合 HDC。

本方案区分三类证据：①本次从现有文件重算或探测的事实；②历史实验已记录的结果；③尚未实施的设计、预测和预算。公式所得 FLOPs、参数数目与算力预算均不代表已经获得 MoE 实验结果。

## 1. 仓库、架构及历史证据

### 1.1 工作隔离与版本

| 项目 | 本次核实结果 |
| --- | --- |
| 原始工作目录 | `C:/Msc_DSML/NLP/token-level-mixture-of-depth`；当前分支是 `codex/readme-readiness`，HEAD 为 `957e8350d03be6ab516e3973cd39ec0eda49ab4f`，不是 latency 分支 |
| 延迟工作目录 | `C:/Msc_DSML/NLP/hdc-latency-20261108`；分支 `codex/latency-20261108`，HEAD 为 `ded91979c47b26b4c8fc6e5aac3813949f26b531`，工作区干净 |
| GitHub | `GaGaSenorita/token-level-mixture-of-depth`；已通过远程接口确认 latency 分支仍指向上述完整 SHA |
| 新工作目录 | `C:/Msc_DSML/NLP/hdc-moe-20261205`，从上述证据提交建立独立 Git worktree |
| 新分支 | `codex/hdc-moe-20261205` |
| AGENTS.md | 检查了祖先目录及两个仓库的项目目录；未发现额外适用的磁盘文件。遵守本会话提供的项目指令 |
| 保留范围 | 原始目录中已有未跟踪 PDF、ZIP、LaTeX、Markdown、图片与构建目录原样保留；不修改简历，不改写历史结果，不重置已有分支 |

两个已知目录实际上属于同一 Git 仓库的不同 worktree。新目录不会自动获得旧目录被忽略的 `outputs/` 和虚拟环境；后续通过只读绝对路径引用旧权重和数据，新产物全部写入新目录下独立的 `outputs/moe_*/`。

### 1.2 当前模型究竟做什么

- Backbone：`bert-base-uncased`，12 层、H=768、FFN I=3072，GELU，取最后一层 CLS 经 dropout / Linear 做 AG News 四分类；未使用 pooler 输出。
- HDC Stage A：第 1–6 层正常执行，每层有分类 off-ramp。现有运行时只有当**整批样本**的熵均小于阈值才整批退出；不是逐样本压缩。
- HDC Stage B：第 7–12 层 Token Router 决定 Attention Query 是否更新。修正运行时保留完整 K/V，并屏蔽 padding key；未选 Query 的 attention 更新为零。
- Attention 的 residual / LayerNorm 仍执行，随后所有 Token 的 FFN 仍执行。这里正是本次 MoE 的替换位置。
- `models/hdc_bert.py` 和 `models/router_tuning_bert.py` 保留历史实现；正确的 query-only / batched 路径位于 `benchmarks/hdc_runtime.py`、`comparator_runtime.py`、`batched_query.py`。后续不能仅复用历史 `forward()` 就假设语义已修复。

历史三阶段训练：①任务微调 Backbone 与最终分类头；②冻结它们，训练前六层 off-ramp；③冻结 Backbone、分类头和 off-ramp，只训练 attention router。11 月新实验用验证集选择各阶段权重，冻结 Backbone 在 eval 模式，训练 Router 时保持梯度通路。旧 `train.py` 使用 test accuracy 选 checkpoint，**不能复用该选择流程**。

11 月公共 Dense 权重：3 epochs 中选 epoch 2，validation accuracy 95.0000%；HDC Router 选 epoch 4，no-exit validation accuracy 95.1000%，阈值在验证集锁定为 0.3。HDC target_keep=0.5；独立 RouterBERT 路由全部 12 层，target_keep=0.7，选 epoch 2。不能把它们解释成完全相同稀疏预算的比较。

### 1.3 用户所列结果的核实

已阅读四份指定文档、两组配置、原始 summary、semantic diagnostic、padding attribution 和历史独立审计记录；本次另外从 **63 份 CSV / 32,256 次 batch 调用**重新计算所有 21 个配置的 P50/P95，均与汇总一致。该工作是文件重算，不是重新物理计时。

| 历史结论 | 核实结果及限定 |
| --- | --- |
| RouterBERT 91.5395% → 94.6579% | 正确；同一份 11 月新训练权重，compact K-by-K 对比 full-K/V query，7,600 条 test，正确数 6,957 → 7,194；416 条预测不同 |
| HDC 93.3421% → 93.9474% | 正确；11 月 8 日协议的 legacy/query、Batch 1 对照。不能据此推断已丢失的课程权重也有相同变化 |
| RouterBERT B32 P50 291.162 → 149.274 ms | 正确；同权重 loop → batched，后者因 Kmax padding 实际执行 FLOPs 更多 |
| HDC B32 P50 222.798 → 152.933 ms | 正确；同权重 loop → batched；历史独立审计记录 B1/8/32 全部 7,600 条预测均一致 |
| Dense/HDC batched B1 | Accuracy 94.6316% / 93.9474%；P50 8.058 / 2.380 ms；P95 **9.389 / 14.514 ms**，中位数收益不等于尾延迟收益 |
| HDC B1 总矩阵 FLOPs 降低约 69.38% | 记录为 69.376%；对应实际计时输入组，不能直接用于不同 batch 分组 |
| 学习到的 Gate 贡献约 0.299% | 正确；分母为完整 Dense 矩阵 FLOPs。归因是固定退出路径的解析反事实，不是另外一次速度测试 |
| FFN 占单层矩阵 FLOPs 约 64.86% | 正确；H=768、I=3072、T=128、MAC=2，`4THI / (8TH² + 4T²H + 4THI)` = 64.8649% |

11 月 9 日 B32 Dense P50 为 149.120 ms，Router batched 为 149.274 ms；重复区间重叠，**未证明 Router 比 Dense 快**。HDC batched 与 HDC exit-only 的 B1 P50 为 2.380 / 2.376 ms，现有证据不支持保留 Attention Routing 一定有额外部署价值。

11 月 8 日和 9 日属于两个独立协议：例如前者 Dense B1 P50 是 9.887 ms。不能从两个协议挑选数字拼成一次公平比较。现有结果是一套公共 Backbone、单个训练 seed、单数据集和单笔记本的证据。

## 2. 可复用资产及实际环境

下列路径相对旧延迟目录；本次重新计算主要文件 SHA256，与历史记录相符，完整值见同目录的 `moe_inventory_20261205.json`。

| 资产 | 当前可用性 | 复用方式 |
| --- | --- | --- |
| `outputs/latency_20261108/stage1_best.pt` | 存在，438,106,713 bytes；包含 Dense Backbone，也附带 HDC 模块 | 仅提取 `bert.*`、`classifier.*` 初始化共同 Dense teacher 和各学生；不要误把整个 checkpoint 的附加模块计入纯 Dense |
| `stage2_best.pt` / `stage3_best.pt` | 都存在；大小各约 438 MB | 第三阶段复用 off-ramp / HDC；第一阶段不用 attention gate |
| `outputs/comparator_audit_20261109/deebert_best.pt` / `router_best.pt` | 存在且 hash 匹配 | 后续历史对照和语义验证 |
| `outputs/latency_20261108/data.pt` | 存在，293,789,980 bytes | 只读 mmap；114,000 train / 6,000 validation / 7,600 test；现成 `[N,128]` 张量 |
| `split_indices.json`、manifest、配置、history | 存在 | 固定原始样本索引、revision、种子和选择历史 |
| HF 本地缓存 | 固定 revision 的 config、tokenizer、vocab、safetensors 均存在 | 离线构造模型；无需下载 Backbone |
| 原始课程权重 | 本次在原始仓库未找到可用 task checkpoint | 课程结果可作背景，不作为可恢复的速度/精度基线 |
| 旧 off-ramp CLS 特征缓存 | 已有，但不是 MoE 所需的 token 中间状态 | 不能用它替代 FFN 输入；避免缓存全量逐层 token features |

现有训练/验证数据每类分别为 28,500 / 1,500 条。有效长度均值约 52.815 / 52.995，验证集 P50=51、P95=82；T=128 中存在大量 padding。后续必须对 padding 优化作独立归因。

| 环境项 | 2026-12-05 实查 |
| --- | --- |
| GPU | NVIDIA GeForce RTX 5050 Laptop，8,151 MiB，compute capability 12.0，Windows WDDM |
| 驱动 | 610.74；历史报告为 610.60，因此后续重新测全部对照，不能沿用旧毫秒数 |
| Python | 旧延迟目录 `.venv/Scripts/python.exe` 可用，3.13.11；系统 PATH 的 `python` 是不可运行的 WindowsApps 别名 |
| PyTorch / CUDA runtime | 2.10.0+cu128 / 12.8；`torch.cuda.is_available()` 为 true；不要把 nvidia-smi 的 13.3 能力上限当作 wheel runtime |
| Transformers / datasets | 4.57.6 / 5.0.0；仓库 requirements 中 datasets 为 4.5.0，不能盲目重装并宣称环境不变 |
| 内存 / 磁盘 | 可见 RAM 约 15.71 GiB，调查时可用约 2.45 GiB；磁盘可用约 215 GiB，均为瞬时读数 |
| MoE 依赖 | `torch._grouped_mm` 和 `F.grouped_mm` 存在；未安装 Triton、MegaBlocks、DeepSpeed |
| 原生算子探测 | BF16 的 768→1536→768、不同专家 token 数 `[32,64]` 以及空专家 `[32,0,64]` 均前向成功，结果与逐专家 matmul 在该随机输入上完全一致 |

上述探测没有训练模型，也没有测速度；未验证 Grouped GEMM 的训练反向、完整 dispatch、GELU/bias 融合、所有 dtype 或所有形状。后续先以可微的普通 PyTorch expert loop 训练，原生 grouped 算子优先用于推理候选。无需现在安装复杂依赖或租用云 GPU。

## 3. 技术可行性与文献判断

**H1 有合理依据，但直接四等分后 Top-1 保持原精度不是代数保证；H2 是独立的工程问题。**

| 一手资料 | 对本项目的启示与边界 |
| --- | --- |
| [MoEfication，ACL Findings 2022](https://aclanthology.org/2022.findings-acl.71.pdf) | 按 FFN 中间维度分组和学习专家选择，最贴近固定参数问题。但文中的 BERT 实验先把 GELU 改为 ReLU 并继续预训练；不能直接套用其效果到当前 GELU BERT-base |
| [G-MoEfication，EMNLP 2024](https://aclanthology.org/2024.emnlp-main.563.pdf) | 讨论非 ReLU 激活及跳过专家时的信息损失；提供保留代表值的思路。当前先保留 GELU，若简单方案失败且误差分析支持，再单独评估补偿机制 |
| [D2DMoE，NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/file/4c2092ec0b1370cce3fb5965ab255fae-Paper-Conference.pdf) | 专家贡献回归、稀疏化及 dynamic-k 都有参考价值。第一轮只借鉴贡献诊断，不同时引入 dynamic-k、激活稀疏正则和 attention 投影替换 |
| [Sparse Upcycling，ICLR 2023](https://arxiv.org/html/2212.05055v2) | 支持从已训练 Dense 权重起步；典型方法复制整个 FFN、增加总参数，不能原样作为固定参数方案 |
| [Upcycling LLMs into MoE](https://arxiv.org/html/2410.07524v2) | 专家细分时的输出尺度及 softmax/top-k 次序都重要；其中扩容、virtual grouping、特定激活缩放公式不能直接搬到 GELU 固定参数模型 |
| [Switch Transformers，JMLR 2022](https://www.jmlr.org/papers/volume23/21-0998/21-0998.pdf) | Top-1 使用选中概率、FP32 Router、负载均衡可参考；本方案采用 dropless，避免容量限制改变分类语义 |
| [PyTorch 2.10 grouped_mm](https://docs.pytorch.org/docs/2.10/generated/torch.nn.functional.grouped_mm.html) / [HF experts backend](https://huggingface.co/docs/transformers/v5.0.0/experts_interface) | 解释 loop、batched、grouped 的形状与适用条件。HF v5 文档不表示本机 v4.57 BERT 已有即插即用 MoE；以本地实际 API、形状探测和后续数值测试为准 |
| [MegaBlocks 官方代码](https://github.com/databricks/megablocks) | dropless 和 block-sparse 执行可参考；当前 Windows 单卡小模型先尝试原生算子，只有诊断表明值得迁移时才评估独立 Linux 环境 |

固定总参数不等于降低常驻权重显存；同一 batch 仍可能用到全部专家。BERT Batch 1 也有几十个 token，不等于自回归解码的一个 token。小 GEMM、分发和权重访问可能抵消算术节省。

## 4. 推荐的具体架构及参数口径

### 4.1 保持 BERT 的 FFN 子层语义

第一轮只替换第 7–12 层 FFN。Attention、前六层、GELU、分类任务及 T=128 保持同一设计；不启用 early exit 或 attention routing。

采用 PyTorch Linear 的权重布局，给 FFN 中间维度划分互不重叠、完整覆盖的索引集合 `S_e`：

```text
W1_e = W1[S_e, :]          b1_e = b1[S_e]
W2_e = W2[:, S_e]          专家内部不设置 b2_e
f_e(x) = GELU(x @ W1_e.T + b1_e) @ W2_e.T
DenseFFN(x) = sum_e f_e(x) + b2
```

每层只保留一个原始 `b2`，不复制 E 份。合并专家输出后，执行一次原始输出 dropout，再加一次 residual，最后执行一次原始 FFN output LayerNorm：

`LayerNorm(x + Dropout(MoEFFN(x)))`。

不在每个专家内部重复 Residual / LayerNorm / 输出 dropout。expert 的输入是该层 attention residual + LayerNorm 后的状态。attention 和 MoE 是两个串联子层，后续融合时不把二者的 mask 混成同一个含义。

**正确性模式**：`all_experts_sum` 绕过 Router 权重，以单位系数执行全部专家。转换前后应恢复 Dense FFN 及完整分类 logits，只允许浮点累加顺序误差。这个测试在任何缩放/微调之前执行；专家训练后只能与其“重新拼接后的当前 Dense FFN”相等，不能再声称与最初 Dense checkpoint 相等。

### 4.2 Router 与梯度

每层一个 `Linear(768,E,bias=True)`，输入状态转 FP32 做 logits 与 softmax，`p=softmax(z)`，再取 Top-k；随机小权重初始化、零 bias，避免完全相同分数使所有 token 固定进入同一个专家。

推荐稀疏输出为：

`MoEFFN(x) = b2 + s_l * sum_{e in TopK(p)} (E * p_e(x)) * f_e(x)`。

- softmax 在**全部 E 个专家**上算，选中概率不再归一化。Top-k 索引本身不可导，但选中概率可导；任务损失沿该连续权重向 Router 传播，softmax 分母也关联未选中 logits。
- 不使用 Top-1 后 softmax/归一化，因为其权重恒为 1、失去该任务梯度。无需第一轮引入新的 STE 或 Gumbel 路由。
- `E*p_e` 在均匀概率时约为 1，消除额外的 1/E 缩幅；**仍不能恢复未执行专家的贡献**。
- `s_l` 为训练集校准的固定标量 buffer，初始为 1。可用局部重建的最小二乘解 `sum(u*y)/sum(u*u)`，限制在 `[0.25,E]`，其中 y 是 teacher FFN 去掉 b2 的输出、u 是当前选中加权专家和；记录截断与误差。冻结 Router 后拟合，再进行任务微调；不使用 test，不把 `E/k` 当作必然正确缩放。
- 校准缩放可折叠进每层各专家 W2，无额外可训练参数；保留未缩放转换快照。全专家恢复测试显式使用原始转换权重、单位系数，不能把训练后的加权平均当作恢复测试。
- 后续如果需要 trainable scale / expert-specific bias，必须作为新配置记录新增参数，不能沿用本表参数量。

### 4.3 参数和理想计算预算

本次直接数 checkpoint：`bert.*` 为 109,482,240，pooler 590,592，四分类 head 3,076。新纯分类模型建议各对照统一不注册未使用 pooler / HDC off-ramp / attention router，因此 Dense 基准为 **108,894,724**。如果实现选择保留 pooler，则所有对应模型统一加 590,592 并分别报告常驻/执行参数，不能混用两种口径。

每层 FFN 原参数为 `2HI + I + H = 4,722,432`；拆分后不变。每个 MoE 层新增 `E(H+1)` 个 Router 参数。LayerNorm 原样保留，已计入模型总参数。

| 配置，仅后六层变化 | E / k / expert I | 设计总参数 | 每个被替换层激活的 FFN 矩阵参数/token | 该层 FFN 理想矩阵比例 | 完整模型理想矩阵 FLOPs 降幅，含 Router |
| --- | --- | ---: | ---: | ---: | ---: |
| Dense | 1 / 1 / 3072 | 108,894,724 | 4,718,592 | 100% | 0% |
| MoE-A | 2 / 1 / 1536 | 108,903,952 | 2,359,296 | 50% | 16.206% |
| MoE-B | 4 / 2 / 768 | 108,913,180 | 2,359,296 | 50% | 16.195% |
| MoE-C | 4 / 1 / 768 | 108,913,180 | 1,179,648 | 25% | 24.303% |
| MoE-D | 8 / 1 / 384 | 108,931,636 | 589,824 | 12.5% | 28.336% |
| Narrow-1536 | 单 FFN / 1536 | 94,729,732 | 2,359,296 | 50% | 16.216% |
| Narrow-768 | 单 FFN / 768 | 87,647,236 | 1,179,648 | 25% | 24.324% |

表中是**拟议模块定义的精确计数/公式预测**，不是尚未实现模型的实测计数。正式实现再用 `sum(p.numel())` 校验。MoE-A 比 Dense 多 9,228 个参数，约 0.0085%；MoE-B/C 多 18,456，约 0.0169%。可以称基本等参数，不能称严格相等。

计算假设：12 层都执行、T=128 的位置全部计算、无 dispatch padding，MAC=2；Dense 总矩阵 FLOPs 为 22.347257856 GFLOPs/text。理想节省约为 `0.5 × 64.8649% × (1-k/E)`，再扣 Router。表中的 75% 是 MoE-C **被替换层 FFN** 的节省，不是整模型节省。

Activated Parameters 报三种不同口径：①上表 FFN matrix/token；②完整执行路径上共享 Attention 矩阵、前六层 FFN、所选后六层 experts 和全部 Router 权重，再单列 bias/LN/实际查到的 embedding rows、CLS head；③一个请求/batch 所触及专家的参数并集。不能用①代替②，也不能把每 token 的减少当作③或显存同比减少。全深度的②矩阵部分可校验为 `12*4H² + 6*2HI + 6*2HI*k/E + 6HE`，分类头仅用于 CLS。

## 5. 初始化、训练与防坍塌

### 5.1 小规模校准先回答“丢掉了什么”

从原训练集固定分层取 1,024 条校准数据，包含在后续 pilot 训练集内；每层最多采样 32,768 个有效 token，分块处理。仅对后六层采集 FFN 输入/输出，不保存全量 114,000×128×768×6 的巨大缓存。

先比较两种等宽 partition 的局部重建误差：固定随机置换后等分，以及对 W1 神经元向量做 balanced clustering；同步置换 b1 与 W2。用训练校准数据选择重建误差较小者，不把连续切片当作已具有专家专业化。

在这个小集合上可以执行所有专家、计算各候选专家/组合的重建误差，构建 Router 教师目标：E2/k1 只需两个候选，E4/k2 最多六个候选。这只是离线校准，记录时间；不作为稀疏推理速度或稀疏训练成本。把最优组合的选择做诊断参照，不能称其为可部署 oracle 或分类精度上界。

Router 先进行最多 200 steps 的目标分布拟合及局部重建（专家冻结，LR=1e-3）。E2/k1 用最佳局部重建专家 one-hot；E4/k2 用最优组合的均匀分布。随后按当前路由拟合上述每层 scale；冻结全部 expert 的小规模验证给出 router-only 起点。若局部近似仍明显失真，不据此立即否定可训练专家的 H1。

### 5.2 主要训练配置

| 项目 | 预设方案 |
| --- | --- |
| 公共 teacher | 锁定现有 Dense epoch-2；先缓存 train / validation 四分类 logits，约 1.8 MB 的 train FP32 logits；不需训练时常驻两个大模型 |
| 训练参数 | 后六层 expert FFN、其 FFN output LayerNorm、最终分类头、MoE Router；Narrow/Dense-adapt 训练对应同类模块 |
| 冻结参数 | Embeddings、前六层、所有 Attention 参数；不把“Backbone 冻结”写成专家也永久冻结 |
| 自动求导 | 仅冻结前缀可用 no_grad；后半段冻结 attention 权重仍需把梯度传给前面的 expert，不能整个后半段包 no_grad |
| Precision | BF16 autocast，Router logits/softmax FP32；模型主参数/AdamW 状态按实际实现记录；FP32 验证为主 |
| Batch | 32；若实际 smoke OOM 则微批 16 × accumulate 2；所有候选一致，统计/损失按有效样本或 token 正确加权 |
| Optimizer | AdamW；experts/LN/head LR=2e-5，Router LR=1e-4；weight decay=0.01，bias/LN 不衰减；10% warmup，gradient clip=1 |
| Dropout | 冻结部分 eval；训练中的 FFN 输出 dropout 与最终分类 dropout=0.1；Dense-adapt/Narrow 使用相同规则 |
| 主损失 | `CE + T² KL(teacher || student) + 0.01 * mean_layer(L_balance)`；T=2，KD 系数=1；CE 按样本均值 |
| 均衡项 | `L_balance = E * sum_e(f_e * P_e)`；P 为有效 token 平均 softmax 概率，f 为选中分配次数/(k×有效 token 数)，f 停梯度 |
| Pilot | 固定 seed 42，从 train 分层取 16,000 条，1 epoch=500 optimizer steps；同一输入顺序与更新预算 |
| 正式单 seed | 114,000 条，每模型最多 3 epochs；按 validation Accuracy 选 checkpoint，同分用较低 CE，再同分取较早 epoch；最后锁定稀疏度与后端 |

在梯度累积下，每个 microbatch 计算的均衡损失并不严格等于整个 batch 的乘积；若改为微批，预先明确按有效 token 加权的 microbatch 均衡目标并在所有 MoE 候选一致执行，不能声称目标完全未变。第一选择仍是完整 batch 32。

专家输出不硬性对应四个新闻类别，尤其 token 级路由没有“一类一个专家”的保证。监控每层有效 token 分配比例、max/mean load、CV、router entropy、空专家率、专家梯度范数、按类别/长度的路由；检查“负载均衡但专家输出相同”的另一种退化，必要时做专家输出相似度和验证集路由打乱诊断。

使用 dropless dispatch：所有选中 `(token, expert)` 都执行，不设置会丢 token 的 capacity 上限；任何溢出必须精确回退到较慢路径并计入耗时。PAD 不参与均衡统计，CLS/SEP 是正常有效 token。推理关闭训练统计与 loss，不在每层调用 `.item()`。

如果连续 200 steps 任一专家有效分配率低于均衡期望的 10%（E2 为 5%），或 max/mean >2.5，触发诊断而非继续盲训；E2 无法达到后者，因此还必须检查低利用率。先查梯度、ties、PAD、缩放。仅允许一次有记录的均衡系数 0.01→0.03 恢复尝试；其余改动另立 run，不能覆盖原结果。均衡不是越强越好，不要求每个小 batch 严格均分。

## 6. 最小实验矩阵、优先级和资源上限

### 6.1 首轮必做与条件扩展

| 优先级 / ID | 实验 | 必要性 / 进入条件 |
| --- | --- | --- |
| P0 / C0 | Tiny + 真实权重的 all-expert 恢复、数值/梯度/计数测试 | 最便宜地排除切片、bias、sum、mask、scatter 错误；失败即停 |
| P0 / D0 | 现有 Dense，重新 validation 和同机计时 | 零训练成本的主要基准；不直接拿历史毫秒数比较 |
| P1 / D1 | Dense-adapt，后六层同类参数继续训练 | 排除“多训练一遍”造成的效果；包含相同 teacher/KD/更新预算 |
| P1 / N1 | 后六层 Narrow Dense 1536 | 与 A 相同 FFN 算术预算，说明静态缩小本身能达到什么 |
| P1 / A | 2×1536、Top-1，后六层 | 最少 dispatch 和较大 GEMM；已覆盖整模型约 16% 的算术目标 |
| P2 / B | 4×768、Top-2 | A 有精度/专业化疑问时，以相同激活宽度测试组合选择；比 A 多 dispatch，不能预设更快 |
| P2 / C + N2 | 4×768、Top-1 + Narrow 768 | 只有 50% FFN 档已具竞争力时，尝试约 24% 整模型节省 |
| 暂缓 / D | 8×384、Top-1 | 激进的信息削减与更多小 GEMM；第一轮信息增益不足 |

Narrow 初始化不能故意设弱：用同一训练校准集的 `mean(abs(GELU activation_j)) * norm(W2[:,j])` 对神经元排序，取对应宽度，联动切 W1/b1/W2、保留一次 b2；使用同样的局部缩放和 CE/KD 微调。报告它总参数更少，因此是计算匹配对照，不是总参数匹配对照。

先做 D1/N1/A 的 16k pilot。Pilot 与 full-data teacher 不能作“相同从头训练数据量”的宣称，因为各学生都继承了在 114k 上训练的 checkpoint；这里只比较追加适配预算。Pilot validation 固定取 1,500 条分层样本用于诊断，晋级前检查全部 6,000 条。

Pilot 在 full validation 相对 D0 降低 ≤2 pp、无持续坍塌且损失正常，才进入 full-train；这只是宽松的**筛选阈值**，最终目标仍是 ≤1 pp。明显不达标时，最多一次针对性修复或运行 B 来判断问题，不能无上限扫参。正式结果 D0=95% 时门槛为 ≥94%；若同精度复测 D0 不一致，先解释环境/实现差异，不移动门槛掩盖问题。

默认正式阶段只保留一个 MoE 候选、其 Narrow 对照和 D1，各最多 3 epochs。若 MoE 与 Narrow 无可重复优势，保留 Narrow 作为简洁部署候选，结论是“本预算下尚未证明动态选择的额外价值”，而不是删除对照。

### 6.2 预算是估计，批准后以 smoke 修正

历史 Dense 每 epoch 约 674–695 秒，旧 Router smoke 每 step 约 0.123 秒；新 experts 训练和 dispatch 的成本尚未测量。以下为本机独占 GPU 条件下的排程区间，不是承诺：

| 工作 | 预计 GPU 占用 | 备注 |
| --- | --- | --- |
| C0、teacher logits、分层校准、资源 smoke | 0.3–0.8 小时 | CPU 开发时间另计；不缓存全量 token 特征 |
| D1/N1/A 三个 pilot | 0.2–0.7 小时 | 校准/验证包含在排程中；不是完整训练 |
| 一个 MoE + Narrow + D1 的正式单 seed | 1.5–3.5 小时 | 3×3×ceil(114000/32)=32,067 steps 上限；按实测秒/step更新 ETA |
| 第一批模型级实现对照与确认 | 0.5–1.0 小时 | 先少量场景筛选，通过才做五轮确认 |
| 首轮总上限 | **6 GPU 小时** | 包含条件性小修复；预算到点保存 checkpoint 与证据，停止并汇报 |
| 后续种子 123/456 | 约 2–5 GPU 小时，另阶段 | 对获胜 MoE、Narrow、D1 同步追加；共享 Dense 初始权重，因此只是适配 seed 复现 |

优先预计训练峰值约 3–6 GiB VRAM，但尚未实测；本机 RAM 比显存更需注意。只加载一个学生、teacher logits 和必要 mmap 分块，及时释放 teacher/state_dict；预留约 10–20 GB 磁盘给正式首轮的 checkpoint、优化器和日志。达到显存约 7 GiB 或主存换页明显时先调整微批/缓存，不后台并行跑多个训练。

代码开发/验证预计约 1–2 个工作日，受 Windows 算子和缓存适配影响；与 GPU 小时分开报告。首轮不自动租云卡、不安装/升级全局环境、不启动 IMDB 或服务工程。

## 7. 稀疏推理实现与公平计量

### 7.1 后端逐级推进

1. **Naive expert loop**：将已选择的 token 按专家取出，执行两个 Linear + GELU，按原 token 索引加权累加；没有 token 的专家跳过。这是精确的稀疏参考与训练首选，但同步/小 GEMM 可能慢。
2. **一次分发与打包**：flatten token 和 k 个 assignment，对 expert ID 排序、构造 token permutation / counts / offsets；重复使用映射完成两次投影及 inverse scatter。按专家而非逐 token 循环，最多 E 次；多层隐藏状态变化后必须重新路由。
3. **按专家 padding 的 bmm**：把各 expert token pack 到相同/分桶长度，权重保持 `[E,I_e,H]` / `[E,H,I_e]`，避免每 token 复制整份权重。统计真实 padding 和负载；若 `sum(padded expert tokens)` 远大于 `k*Nvalid`，不能记成理想 FLOPs。
4. **原生 Grouped GEMM**：ragged 2D tokens + 3D expert weights + device offsets，两次 grouped_mm，中间分开处理 bias/GELU，最后 scatter-add。先验证实际 BF16、布局、空专家和尾部 token；当前 tiny forward 已说明有尝试价值，训练仍可用 loop。

不使用“计算全部 experts，再 mask”作为加速实现。它只可用于 correctness reference / 离线校准。极端不均衡不得无声 drop token；fallback 计入实际路径。

HF 文档中的按 token 展开权重的 bmm 对 BERT 的 `B*T*k` 可能产生很大临时张量，因此不是默认方案。先不引入 Triton、自写 CUDA 或多 GPU expert parallel。`torch.compile` 仅在所有对照都有公平机会且当前环境实测可用时增加为独立后端；不可把 eager Dense 与单独优化 MoE 当最终部署对照。

### 7.2 Padding 对照必须存在

- 第一阶段准确性训练可以对 PAD 也路由以维持固定形状，但训练损失/利用率只统计有效 token；实现中必须显式记录 `pad_policy`。
- 主架构归因先固定 `pad_policy=compute_all`，Dense/Narrow/MoE 都处理 T=128；此时上述理想表适用。
- 后续工程加入 `pad_policy=valid_only`：只对有效 token 执行 FFN；提供同样去掉 PAD FFN 的 Dense / Narrow 对照。每层仍屏蔽 padding key，比较有效位置和最终 logits；不要求未使用 PAD hidden state 与原值相等。
- 至少形成 Dense-all / Dense-valid / MoE-all / MoE-valid 四个观测。分别报告 padding 收益和专家稀疏收益，不把二者合并归给 learned routing。Attention 若继续 padded，其完整形状仍计入 FLOPs。
- 另外做长度桶和动态 padding，所有模型共用相同输入及 tokenization；不能让 MoE 看到更短的序列却对比 Dense 的 128。

### 7.3 同权重同路由正确性

固定同一 checkpoint、输入、precision 和每层路由，比较 reference loop、packed bmm、grouped。先 replay 固定 expert IDs / weights，避免前层微小误差改变后层 Top-k，混淆 dispatch 正确性；再做实时 Router 的完整验证并报告 route disagreement、logit 误差及预测差异。

建议预注册阈值：FP32 子层 `atol=1e-5, rtol=1e-4`，完整 logits `atol=2e-4, rtol=1e-4`；BF16 同路由初始 `atol=5e-2, rtol=2e-2`，同时比较相对误差/RMSE和预测。Tiny、实际权重的混合路由/单专家/空专家/非连续输入、B1/8/32、PAD、k=1/2 都覆盖。确认集上同 precision 的后端预测必须一致才称作同语义加速；不一致先分析，不能用较高 accuracy 抵消实现错误。BF16 对 FP32 属于精度配置变化，单独评估质量和路由，不能套用同 precision 的逐位要求。

新增有意义的梯度测试：关闭辅助 loss 后 Router 仍有有限非零梯度；被选 expert 收到梯度，未选 expert 不执行；统计开关不改变 logits；shape-based FLOPs 能在 tiny mm/bmm case 对上独立算式/可用 profiler。随机小测试只证明机制，不证明真实精度。

### 7.4 计时协议和最终指标

| 类别 | 固定协议 |
| --- | --- |
| 质量 | Accuracy、Macro-F1、每类 precision/recall；先 validation，最终锁配置后 test。主判据为相对同条件 D0 ≤1 pp；另报 D1 对照及配对 bootstrap 差值区间 |
| 参数 | actual total / trainable / persistent bytes、每层及路径 activated 参数；Router/bias 单列；未执行 pooler/模块不隐藏 |
| 算术 | MAC=2；count router、完整 attention、实际 FFN GEMM 形状、head；padding、空专家、overflow fallback 单列；理论理想值与 executed-shape 值分开 |
| 不在矩阵计数内 | GELU、softmax、LayerNorm、bias、sort、gather/scatter、内存访问、同步；这些全部包含在实际 wall latency 内 |
| 模型 latency | 输入已在 GPU，eval/inference_mode；同步 wall clock 与辅助 CUDA events 区分；P50/P95/P99，单位 ms/batch；不乘除 batch 冒充单请求延迟 |
| 吞吐 | 独立连续窗口测 texts/s，使用总 texts / 实际 elapsed；不是 `B / P50` |
| 主形状 | B=1/8/32，T=128；后续 T=64/256，重分词/截断同源文本。64 的文本丢失需重新质量评估，256 需新缓存，不能伪造原 128 张量中的内容 |
| 精度/后端 | FP32 eager/TF32-off 用于历史可比诊断；部署导向主比较为统一 BF16 + 同一可用 Attention backend（优先验证 SDPA）。Dense/Narrow/MoE 全部重新测，后端通过验证才采用 |
| 筛选计时 | validation 固定 1,024 条，B1/8/32，每配置 3 轮，30 warmup、每轮至少 256 batch calls；只作筛选，不解释稳定 P99 |
| 确认计时 | 预选至多 4 路径、validation 相同输入组，5 轮、50 warmup、每配置每轮 ≥1,000 calls；轮换顺序，报告各轮数值和区间；重复输入不冒充独立样本 |
| 显存 | 参数常驻、peak allocated / reserved、增量峰值分别记录；新进程/清晰 allocator scope，避免同机加载所有模型污染对照 |
| 分析开销 | router projection、softmax/topk、pack、GEMM、unpack 用独立 instrumentation pass 测；正常计时关闭统计，不每层读回 CPU |
| 环境 | 一次只跑一个 GPU 作业；记录功率、温度、频率、AC 状态、driver、版本和 CPU threads=4；不更改系统持久电源方案 |

本机历史 CUPTI 设备计时曾失败；若再次失败，保留可靠同步 wall-clock / CUDA event 结果和 CPU operator 计数，不伪称已有完整 CUDA kernel profile。profiling 数值不替代正常计时。

H2 的操作性成功门槛：在预声明 B1 或 B32、T=128 的至少一个场景，相对**同精度且适当优化的 Dense**，P50 降低 ≥5% 或实测吞吐提升 ≥5%，五轮方向一致；同时 P95/P99 不恶化超过 5%，或明确作为尾延迟更差的 trade-off 而不宣称满足部署门槛。用确认批次而非筛选最优轮次作证据；报告 Narrow 对照，不只比较 Dense。若主要收益只来自 padding 或 BF16，则不得记为 MoE 的独立收益。

这是预设的最小有意义效应标准，不是保证；区间仍需考虑笔记本功率漂移，不能将重复区间称为跨硬件统计保证。正式 test 质量与 timing 只在模型和后端锁定后运行，test 结果不再触发本轮超参调整。AG News test 已在历史项目中多次被查看，应如实称“既有公开 benchmark 的冻结最终评估”，不能说从未见过。

## 8. 停止条件和决策

| 观察 | 决策 |
| --- | --- |
| all-expert sum 不恢复 Dense、Router 无梯度、scatter/token 数不守恒 | 停止训练/性能比较，先修正实现；保存失败用例 |
| A 精度达标，Narrow 同等或更好且更快 | 支持缩小 FFN 的价值；暂未证明 MoE 额外价值。保留简洁模型，最多用 B 进行一次有针对性的辨别 |
| A 达标，B 在同激活预算下提高质量但更慢 | 保留质量/速度 Pareto；不能把 B 的精度优势描述成 H2 成功 |
| A/B 经过有限修复仍下降 >1 pp | 在已声明预算下 H1 未获支持；先分析逐层误差，再决定只改更少层或训练更久，需新配置，不能降低评价门槛 |
| ≥2 pp 的 pilot 损失且局部拟合差、无改善趋势 | 不自动进入三轮全数据训练；查看切分/scale，最多一次针对性修复 |
| H1 达标，loop 慢但 grouped/packed 明显改善 | 按同权重路由验证推进 H2；改善必须最终对比优化 Dense/Narrow |
| FLOPs 降低，但最佳原生实现所有主要场景均无 ≥5% 改善 | 接受 H1/H2 分离的负结果；最多做一次 profiler 定位。若主要是访存/dispatch且无明确低成本修复，停止内核工程 |
| 持续 expert starvation 或负载 padding 吞掉大部分算术节省 | 按预设一次均衡恢复；仍失败则该配置停止，不 drop token 来制造速度 |
| A 有质量余量且 H2 有希望 | 才进入 C+N2 的更强压缩；D 需另有证据才考虑 |
| 任意 NaN、hash/输入不一致、OOM、预算超过 6 GPU 小时 | 安全停下并写入 status；不覆盖、不静默改配置继续 |

学习路由是否有效还可作一次 validation-only 诊断：固定各层负载，打乱 token 到专家的对应关系，观察质量变化；若同质量并非必然失败，但不足以宣称显著专业化。该诊断不是部署候选，不额外用 test 调整路由。

## 9. 预计代码改动与可执行交付约定

本次实际只新增本方案和核实清单。下表是**批准后计划**，文件/API 尚未实现，不可把下列命令当作当前可运行工具。

| 拟新增/修改文件 | 职责 |
| --- | --- |
| `models/fixed_budget_moe.py` | ExpertBank、FP32 Router、共享 bias、all-expert reference、loss/统计独立返回 |
| `models/moe_bert.py` | 独立 MoE/Narrow BERT 包装；显式控制 layer 列表、冻结范围、pooler、pad policy |
| `benchmarks/moe_conversion.py` | 安全 checkpoint 映射、balanced partition、Narrow 选择、校准、参数统计与 hash |
| `benchmarks/moe_dispatch.py` | loop / packed-bmm / grouped 后端，固定路由 replay，无声 fallback 禁止 |
| `benchmarks/train_moe.py` | train/validation loader、teacher logits、pilot/正式适配、epoch resume、训练预算 |
| `benchmarks/measure_moe.py` / `moe_flops.py` | 新协议调度、P99/throughput、实际形状计数、padding/专家收益归因 |
| `configs/moe_agnews_20261205.json` | 架构、数据 hash、种子、损失、split、backend、预算、停止条件；每次实质改变生成新 run ID |
| `tests/test_moe_conversion.py` / `test_moe_dispatch.py` | 恢复语义、混合/空专家、数值及梯度、dropless、PAD、参数与 FLOPs |
| `tests/test_moe_protocol.py` | 拒绝 test 选模型、拒绝混合 hash/resume、后端和输入配对 |
| `docs/moe_results_*.md/.json` | 将来记录实际训练/性能、失败及限制，不能覆盖旧报告 |
| 第三/四阶段文件 | `models/hdc_moe_bert.py`、`benchmarks/compare_hdc_moe.py`、`service/`、`benchmarks/load_test.py`，本轮不建立 |

优先组合/调用原 benchmark 的 hash、分组、timing、throughput 辅助函数；其 HDC-only FLOPs 公式和默认 test 数据入口必须另行适配，不复制整个旧 pipeline 后直接运行。历史 `train.py` / `models/*` 主类与报告保持不动；只有明确需要复用的公共接口才做最小兼容修改。

拟议执行顺序（批准并实现后）：

```text
python -m unittest tests.test_moe_conversion tests.test_moe_dispatch tests.test_moe_protocol
python -m benchmarks.moe_conversion --config configs/moe_agnews_20261205.json --phase prepare
python -m benchmarks.train_moe --config configs/moe_agnews_20261205.json --phase smoke
python -m benchmarks.train_moe --config configs/moe_agnews_20261205.json --phase pilot
python -m benchmarks.train_moe --config configs/moe_agnews_20261205.json --phase selected
python -m benchmarks.measure_moe --config configs/moe_agnews_20261205.json --split validation
```

最终评测需要独立 `--phase final-test --lock-manifest <锁定文件>`，训练入口不提供 test 选 checkpoint；默认禁止覆盖非空 run。新 run 保存 source/config/checkpoint/data/indices/partition/precision/backend identities、允许复现的原始时间与路由记录。先写临时文件再原子替换自身状态；不向旧 source_run 写入。

批准后使用旧可运行 interpreter、从新 worktree 导入项目即可开始；若需新依赖再在新目录创建隔离环境、固定环境快照，不改旧 `.venv` 或全局 packages。

## 10. 融合 HDC 与部署前服务路线

### 10.1 融合的门槛和消融

只有独立 MoE 有明确质量证据，并且性能结果值得继续，才进入 HDC。先比较 Early Exit + MoE；Attention Routing 作为可选择的增量，而非必须保留的项目标签。

| 对照 | 控制关系 |
| --- | --- |
| Dense / MoE-BERT | 独立深度不变，确定 MoE 的净效果 |
| Early Exit only / Early Exit + MoE | 相同前六层、off-ramp、阈值；隔离后六层 FFN 的变化 |
| 原 HDC / HDC + MoE | 同 Attention query-only 语义、同路由实现，检查新增 MoE 的影响 |
| Early Exit + MoE / HDC + MoE | 在 MoE 基础上单独判断 Attention Routing 的净收益 |

对改动了后半段 FFN 的模型，旧 attention router 面对不同的深层状态，不能假设仍最优；先做固定模块因果对照，再另列有限的 validation 适配/重选阈值结果。推理实现比较始终固定权重和路由；不能把重新训练收益混入后端加速。

两种节省不能直接相加：11 月 B1 的 1,024 个计时样本中只有 154 个进入完整路由阶段。只改后六层 FFN 对大量已经早退的样本没有作用，通常不会改善这类 HDC 的 B1 中位数；更值得观察难样本尾延迟和大 batch。以相同存活比例作粗略理想估计，MoE-C 额外节省约 `154/1024 × 24.3% ≈ 3.66%` 的完整 Dense FLOPs，尚未扣分发开销，不是再额外节省 24.3 个百分点。

如果 Early Exit + MoE 更好，就采用它。Per-sample Early Exit / 动态 Batch Compaction 作为**后续单独实验轴**，先验证每个样本 logits 与原单样本语义，再计量 compaction 开销；不在首轮同时引入。

IMDB 只有在 AG News 结果能提出明确泛化问题时再开。原始 IMDB task 权重未核实可复用，不能假设零成本迁移；需要独立 train/validation/test 划分、Dense 对照及预算。

### 10.2 部署前评测，仅规划

模型/后端锁定后，以 FastAPI 或相当框架建立本机服务：单 GPU worker、单模型副本、有界请求队列；保持 request ID → prediction 顺序。先单请求，再固定 batch，再 dynamic batching；不从多个 web worker 重复加载模型抢同一 GPU。

| 项目 | 计划 |
| --- | --- |
| 场景 | 并发 1/4/8/16/32；max batch 1/8/32；候选最大等待 0/2/5 ms，在 validation 工作负载选择 |
| 输入 | 固定公开文本与长度分布，记录 tokenizer/revision；长度桶规则对 Dense/Narrow/MoE 一致 |
| 负载 | 既测 closed-loop 固定并发，也测 open-loop 固定到达率直到饱和；记录 offered / achieved rate，避免排队压力被客户端自限流掩盖 |
| 延迟 | 客户端完整 RTT、排队、tokenization、H2D、模型、D2H/postprocess 分开；服务 P50/P95/P99 不沿用离线模型数值 |
| 性能 | 同一 SLO 下可持续吞吐、queue length、batch 分布、GPU 显存、冷启动和稳态分别报告 |
| 基础工程 | health/readiness、结构化日志、model/config version、请求长度/耗时、timeout、非法输入/超长输入/队列满处理；默认不记原始文本 |
| 复现 | 独立 load-test 脚本，固定请求清单/seed/到达率/并发/持续时长，保存失败率、超时和原始延迟，不只保留均值 |
| 启动范围 | 首先 localhost；不在本轮部署或暴露公网服务 |

若端到端收益被 tokenization 或排队吃掉，应报告其占比，并按实际瓶颈决定继续优化或停止。通过离线模型门槛不等于通过服务门槛。

## 审阅时需要确定的范围

建议批准的下一步是：**C0 + D0 + D1/N1/A pilot，达到预设门槛后最多一个 MoE 的正式单 seed 对照和有限推理评测，合计不超过 6 GPU 小时**。B 仅作为有理由的条件候选；C/N2、多 seed、HDC 融合、IMDB 和服务评测留在后续里程碑。

当前完成的是版本/资产核实、历史文件重算、算子能力小探测和本方案。尚无新 MoE accuracy、FLOPs 实测或 latency 结果。
