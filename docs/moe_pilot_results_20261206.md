# Fixed-budget MoE 第一轮进展与中断记录

截至 2026-12-06，已完成正确性检查、权重转换、Router 校准及 D1/N1/A 小规模试跑。**MoE 已通过进入正式训练的验证门槛；正式训练因运行环境的外部遥测审批拦截而中断，尚无正式训练或推理加速结论。**

本轮只在独立工作目录 `C:/Msc_DSML/NLP/hdc-moe-20261205`、分支 `codex/hdc-moe-20261205` 开展。方案提交为 `ca6dc08`，训练实现及已运行配置提交为 `edaafbf`。原课程工作目录中的未跟踪文件保持原状，延迟实验工作目录保持干净；历史权重、结果、简历均未修改。

可机器读取的证据为 [moe_pilot_results_20261206.json](moe_pilot_results_20261206.json)，完整原始记录与 checkpoint 在 `outputs/moe_agnews_20261205/`。报告中的准确率来自重新读取已保存 logits，并在 CPU 上对完整 validation 标签重新计算；没有使用 test 做选择。

## 已完成的模型与训练

- 仅替换第 7–12 层 FFN；Attention 保持完整，未启用 Early Exit 或 Attention Routing。
- MoE-A 为 2 个宽度 1536 的专家，Top-1；分割原 Dense FFN 的 W1、b1 和对应 W2 列，输出 bias 只加一次，Residual 与 LayerNorm 保持原层顺序。
- Router 使用完整专家 softmax，再选择 Top-1，输出权重为 `E * p(selected)`，不将单个选中概率归一化为常数 1；保留任务损失到 Router 的梯度。另有训练集校准得到的固定 scale。
- 前六层与全部 Attention 权重冻结；后六层 FFN、其输出 LayerNorm 和分类 head 可训练。三组采用相同训练范围、数据顺序和优化步数。
- 教师为已有 Dense checkpoint；损失为 CE + 温度 2 的 KD + MoE 平衡损失（权重 0.01）。训练使用 BF16 autocast / FP32 主权重，验证使用 FP32 eager。
- Pilot：seed 42，训练集分层抽取 16,000 条，每组 1 epoch、500 个 optimizer steps、batch 32；每组在完整 6,000 条 validation 上评估。

## 验证结果

| 模型 | 总参数量 | 正确数 / 6,000 | Accuracy | Macro-F1 | 相对原 Dense |
| --- | ---: | ---: | ---: | ---: | ---: |
| D0 原始 Dense | 108,894,724 | 5,700 | 95.00% | 94.996% | — |
| D1 同预算继续微调 Dense | 108,894,724 | 5,706 | 95.10% | 95.099% | +0.10 pp |
| N1 Narrow FFN 1536 | 94,729,732 | 5,682 | 94.70% | 94.699% | −0.30 pp |
| A：2 专家 Top-1 MoE | 108,903,952 | 5,690 | 94.83% | 94.835% | −0.17 pp |

MoE 比 D0 增加 9,228 个 Router 参数，约 0.0085%；属于近似等总参数量，不是严格相等。Narrow 的总参数量更少，因此若最终精度与速度相近，Narrow 仍可能是更合适的部署选择。

MoE 比本轮继续微调的 D1 低 0.267 pp，比同 FFN 计算预算的 N1 高 0.133 pp。对固定验证预测做 10,000 次配对 bootstrap 后：

| Accuracy 差值 | 95% 配对 bootstrap 区间 |
| --- | --- |
| A − D0：−0.167 pp | [−0.450, +0.117] pp |
| A − D1：−0.267 pp | [−0.517, −0.033] pp |
| A − N1：+0.133 pp | [−0.117, +0.383] pp |

这些区间只反映固定 validation 样本的差异，不代表不同训练 seed 的不确定性。**现有证据支持继续检验 H1，但不能宣称 MoE 已显著优于 Narrow。**正式训练的目标仍是相对 D0 下降不超过 1 pp，未放宽评价标准。

仅做 Router 校准、尚未任务微调时，1,500 条诊断 validation 子集为 94.20%；它与上表完整验证集不相同，不用于直接计算提升幅度。

## 正确性、计算与资源

- 真实 checkpoint 的全部专家求和，在 32 条验证样本上恢复 Dense logits：最大绝对误差 `1.9073486328125e-06`，预测完全一致。这验证分割、输出 bias 和残差接线，不等于稀疏 Top-1 已等价于 Dense。
- 当前 19 项 CPU 检查通过，包括 all-expert 语义、Router 梯度、未选专家梯度、PAD 排除、冻结 Attention 上的梯度传递、loop/packed/bmm 输出和梯度、预算互斥与 test 选择禁用。
- 新增计量检查用 CPU profiler 核对了负载不均与空专家时 bmm 的真实矩阵形状：7 个真实 assignment，经 3 个专家 padding 后执行 15 行，不能仍按 7 行记 FLOPs。CUPTI 在本环境提示不可用；本项只依赖 CPU operator 记录，没有声称获得 CUDA kernel profile。
- T=128、12 层完整执行、PAD 全计算、MAC=2 时，矩阵形状公式为 Dense **22.3473 GFLOPs/text**、A **18.7257 GFLOPs/text**，减少 **16.206%**，已包含 Router 投影；N1 为 18.7234 GFLOPs/text。该数字不包含 gather/scatter、GELU、softmax 和同步，不是实测延迟。
- 单个被替换层每个 token 的 FFN 矩阵激活参数从 4,718,592 减为 2,359,296；所有专家权重仍需常驻显存。
- Pilot 的每 50 步窗口中，最低单专家份额为 6.62%，未触发预先设定的持续低于 5% 的停止规则。末 50 步六层的两专家份额分别约为 52/48、29/71、21/79、62/38、70/30、47/53。这是训练窗口统计，不冒充完整验证集利用率。

| 模型 | Smoke 训练峰值显存 | 稳态训练 step 时间 |
| --- | ---: | ---: |
| D1 | 1.60 GiB | 108.0 ms |
| N1 | 1.28 GiB | 83.7 ms |
| A | 1.62 GiB | 104.1 ms |

以上是训练 smoke 的诊断值，**不能用于宣称推理加速**。准备、smoke 和 pilot 成功作业共 487.73 秒；两次受阻作业均按到确认进程退出时的墙钟时间保守计费后，总计 **948.77 秒（15.81 分钟）**，6 小时预算剩余 **5.74 小时**。

## 已准备、尚未运行的推理评测

`benchmarks/measure_moe.py` 已具备以下流程，并通过 CPU 选择逻辑测试；尚未通过真实模型 GPU 全流程验证，因此没有结果表可报告：

1. 统一 BF16 + SDPA，分别筛选 Dense、Narrow 和 MoE 的 loop / packed-loop / bmm / grouped 后端，覆盖 `compute_all` 与 `valid_only`。
2. 固定输入与每层路由 replay，检查 logits 误差；实时路由另报 route disagreement 和预测差异。不能以准确率略高抵消后端不等价。
3. 固定 1,024 条 validation、B=1/8/32，三轮筛选；同语义的优选路径做五轮确认，每轮至少 1,000 calls，保留逐次延迟 CSV、P50/P95/P99、独立吞吐窗口、显存与本地 GPU 温度/功率记录。
4. Dense 先选 padding 策略，MoE/Narrow 使用同一策略，再选择 MoE 后端。`valid_only` 当前仅去掉第 7–12 层的 PAD FFN 行，前六层和 Attention 仍按 padded 形状执行，报告中明确计数。
5. 单独比较动态裁剪 padding 与 FP32 eager 敏感性；不将这些收益归给专家路由。
6. 缺少正确性记录、同 precision 预测不一致、尾延迟恶化过大或仅有不足 5% 的改善，均不能判 H2 成功。

正式训练、推理评测尚未完成；独立 Router/dispatch 分段 profiling、锁配置后的最终 test、HDC 融合与服务评测仍待后续。没有启用额外专家配置、额外 seed、IMDB 或服务部署。

## 当前环境阻塞与恢复条件

2026-12-06 的正式训练两次均在 D1 首个 epoch 的约 200/3,563 steps 后被执行环境终止，均未产生完成 epoch 的 checkpoint。

自动审批第一次明确拒绝训练进程的外部遥测连接，理由是目标不受信任、载荷未被证明适合对外发送。随后加入 HF 离线/禁遥测标记与 Python socket 审计拒绝，验证这些标记和 Python 网络拦截生效后，仅做了一次更安全的重试；自动审批仍拒绝同类外部遥测。未继续重试，未改变代理或规避运行环境限制。

审批结果没有提供该连接的目标地址、载荷或调用栈；不能认定它一定来自 Hugging Face，也不能声称已经排除了原生库或宿主环境通信。`benchmarks/measure_latency.py` 的 `telemetry()` 仅调用本地 `nvidia-smi`，与未经核实的外部通信不可混为一谈。

当前两个进程均已核实退出。中断 marker 已归档，保守预算已回填；`outputs/moe_agnews_20261205/execution_blocked.json` 记录阻塞，离线入口会拒绝再启动 GPU 作业。保留全部 pilot/prepared checkpoint；CPU 汇总与测试可继续执行。

**恢复前必须先证实被拒绝的外联已经消除，或取得用户对该外联的明确批准。**在目标地址和载荷未知时，不应把普通“继续训练”误当作对未知数据外发的授权。恢复后从既定 prepared 初始化开始 D1/N1/A 正式训练，保留当前 trial 记录，继续使用剩余预算；不得改变数据、门槛或用 test 调参。

可立即复核的无 GPU 命令（在本 worktree 中执行）：

```powershell
$moePython = 'C:\Msc_DSML\NLP\hdc-latency-20261108\.venv\Scripts\python.exe'
& $moePython -X utf8 -m benchmarks.run_offline unittest tests.test_moe_conversion tests.test_moe_dispatch tests.test_moe_protocol tests.test_moe_flops tests.test_moe_measurement -v
& $moePython -X utf8 -m benchmarks.run_offline benchmarks.summarize_moe_pilot
```

解除阻塞并归档恢复决策后，下一条预定实验命令仍是 `benchmarks.run_offline benchmarks.train_moe --config configs/moe_agnews_20261205.json --phase selected`。该命令目前会被本地 pause marker 主动拒绝。
