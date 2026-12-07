# 运行环境调查：当前结论与证据边界

**结论：尚未查明被自动审批拒绝的真实目标地址、发送内容或调用栈；本轮没有再次启动 GPU 训练。**目前不能把“Python 导入阶段无遥测”扩大为“完整 GPU 运行无外联”。用户明确不授权未知外发，因此暂停记录保留。

本轮完成了定向环境检查，没有重做模型代码全面审查、原 19 项模型检查或 pilot。新增隔离入口的 8 项 CPU 检查通过。本轮 GPU 用时为 0，剩余预算仍为 20,651.23 秒（约 5.74 小时）。

## 已核实的事实

| 检查对象 | 观察结果 | 能说明什么 |
| --- | --- | --- |
| Python 启动器 | venv 为 `hdc-latency-20261108/.venv/Scripts/python.exe`，但 Win32 原生进程映像为 `C:/Users/10537/miniconda3/python.exe` | 进程级防火墙必须覆盖 Miniconda 本体，不能只覆盖 venv 启动器 |
| 环境版本 | torch 2.10.0+cu128；transformers 4.57.6；huggingface_hub 0.36.0；venv 继承系统 site-packages | 本地入口固定这些版本，不安装或升级包 |
| PowerShell 启动文件 | 四个适用 profile 均不存在 | 没有发现 PowerShell profile 上报入口 |
| Python 初始化扩展 | 没有 `sitecustomize` 或 `usercustomize` | 未发现这些扩展注入的通信；不排除其他原生组件 |
| CPU 导入探针 | 只导入真实训练模块，不调用训练、不加载数据/权重、不初始化 CUDA | 属于组件调查，不是重跑 pilot 或模型正确性检查 |
| 有效 HF 设置 | `HF_HUB_OFFLINE=True`、`HF_HUB_DISABLE_TELEMETRY=True`；遥测线程未启动、队列为 0 | HF 禁用设置在这个导入路径确实生效 |
| 已加载组件 | `requests` 已加载；hf_xet、grpc、wandb、sentry_sdk、opentelemetry 均未加载 | 没有发现这些 SDK 在导入阶段启动上报；不能推断 GPU/延迟路径的状态 |
| 训练代码与资产 | 原训练 manifest 的六个源码哈希、配置一致；原 Dense/data 哈希仍一致；7 个本地关键资产另建 SHA-256 清单 | 可从同一 prepared checkpoint 恢复，不需要联网取模型或数据 |
| 当前宿主权限 | 非管理员；NetSecurity/CIM 查询被拒；防火墙 COM 查询也返回 `E_ACCESSDENIED` | 当前工具不能可靠安装或证明系统级阻断生效，不能据此解除暂停 |

CPU 探针结果保存在 `outputs/moe_agnews_20261205/environment_investigation_20261206/cpu_import_probe.json`。探针的作用域明确限定为导入阶段。

## 为什么 pilot 成功不能证明当前正式训练可运行

成功 pilot 在 2026-12-05 运行，正式训练的两次中断在 2026-12-06。两阶段使用同一入口、`train_variant`、模型构造、AdamW 和数据加载器。主要差别是 16,000/114,000 条训练样本、1/3 epochs、500/3,563 steps per epoch 及相应 warmup 总步数；没有找到 `selected` 分支独有的 HTTP/遥测调用。

两次中断都发生在 **D1 Dense** 的首个 epoch，最后保存的进度是 step 200，尚未进入 N1 或 MoE。pilot 的 D1 曾完整运行 500 步。因此现有证据不支持将中断归因于 MoE Router、专家 dispatch 或一个必然在 200 步触发的公共训练逻辑。

准备阶段还已在本地处理全部 114,000 条训练样本，生成 teacher logits 缓存。因此也没有证据把“开始读取完整训练集”视为新出现的在线下载需求。

进程记录：第一次 PID 26312，开始于上海时间 2026-12-06 12:50:47；第二次 PID 38772，开始于 12:53:52。二者均已退出、未完成正式 epoch。我们不知道具体拒绝事件的完整时间戳，也没有可用的网络调用栈。

## 能查到的遥测实现与日志

安装版本的 Hugging Face 实现包含 `_send_telemetry_in_thread`：默认请求形态是 `HEAD https://huggingface.co/api/telemetry/<topic>`，主要携带库/版本和调用方提供的 User-Agent 元数据，显式设置 `token=False`，该实现没有请求正文。这是**候选代码路径**，不是本次被拒绝连接的实际地址或已捕获载荷。

官方支持在导入前设置 `HF_HUB_OFFLINE=1` 和 `HF_HUB_DISABLE_TELEMETRY=1`。本机源码也确认这两个开关会让公共 `send_telemetry` 提前返回。当前入口另设置安装版本支持的 `HF_HUB_DISABLE_XET=1`、`HF_HUB_DISABLE_IMPLICIT_TOKEN=1`，作为本地运行的补充限制；不宣称这些额外设置已解决未知通信。

已定向查看正式训练时间窗内可读的 Codex 持久化日志：只有应用自身的请求/配置记录，没有能关联到两个训练 PID 的拒绝事件、域名或载荷。只读 SQLite 检查覆盖已持久化主数据库，不等于完整审计链。当前日期的可读桌面日志为空，旧 ChatGPT 桌面日志没有覆盖事件时间窗。用户界面也仅显示拒绝摘要。没有据此推断“外联不存在”或“来源一定是宿主”。

当前可能性包括 GPU 原生组件、运行时后续加载组件、宿主进程或审批观测边界；没有证据支持选择其中一个作为已确认根因。本轮未发送探测请求、未修改代理地址、未更改沙盒或审批策略，也未上传本地日志。

## 可执行的恢复方式

准备了 [本地离线运行说明](moe_local_offline_run_20261206.md) 和 `benchmarks/local_moe.py`：

1. 用户在本地管理员终端安装并核实四个精确路径的 Python 出站阻断规则；不创建放行规则，不关闭防火墙，不改变原有规则。
2. 训练使用普通终端，并要求所有带 IP 地址的非 loopback 网卡断开，包括 VPN/WSL 虚拟接口。运行入口通过无需管理员权限的 .NET API 逐阶段检查网络状态。
3. 普通用户如有权限则实时读取防火墙规则；若仅因读取权限不足，则要求最近 12 小时内管理员验证回执，且仍独立要求全机 IP 接口断开。已明确读到规则无效/关闭时直接拒绝，不使用旧回执掩盖。
4. 原 `execution_blocked.json` 不删除。普通启动仍拒绝，`--isolated` 本身不构成授权，必须通过系统检查。单纯传递标志不能启动模型。

这是一条**阻断通信的本地执行方案**，不是批准未知遥测、改变代理来避开审查或宣称根因已定位。断网期间无法在 Work 聊天中监控，需由用户保留本地终端；不能中途重新联网。系统隔离的真实安装与 GPU 全流程尚未在当前受限宿主中运行，失败会停下并保留记录。

已对当前仍联网的真实主机执行只读隔离检查：正确拒绝 FlClash、Wi-Fi 和 WSL IP 接口仍活动的状态，且在拒绝时尚未导入 torch 或启动训练。该结果存于 `environment_investigation_20261206/live_isolation_refusal.json`。

所有本轮训练、模型、checkpoint 与性能结论仍停留在已完成的 pilot。正式训练、GPU 后端确认、Router/dispatch 分段 profiling、最终 test 和四专家探索均未伪造结果；在 E2 证据产生后再决定后续实验，当前不建议直接融合 HDC。

参考：

- [Hugging Face 官方环境变量](https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables)
- [Microsoft：New-NetFirewallRule](https://learn.microsoft.com/en-us/powershell/module/netsecurity/new-netfirewallrule?view=windowsserver2025-ps)
- [Microsoft：Windows Firewall rule precedence 与完整程序路径](https://learn.microsoft.com/en-us/windows/security/operating-system-security/network-security/windows-firewall/rules)
- [Microsoft：INetFwPolicy2](https://learn.microsoft.com/en-us/windows/win32/api/netfw/nn-netfw-inetfwpolicy2)
