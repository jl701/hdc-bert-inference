# 本地离线执行：正式 D1 / N1 / MoE-A

**这份说明不需要放行任何未知遥测。**当前 Work 工具无权验证系统防火墙，无法安全恢复 GPU 作业；以下操作由你在本机终端执行。训练源码、配置、prepared checkpoint、模型选择规则及剩余 5.74 小时 GPU 预算均不变。

入口：`benchmarks/local_moe.py`。它使用本地缓存，不下载模型或数据；不会重跑 prepare、smoke、pilot。正常 `train` 自动顺序运行 D1/N1/A，各 3 epochs；完整 validation 选 checkpoint，不使用 test。

**先读完本文件并保留在本地。断网后聊天暂时不可用。**接通电源，不合盖、不休眠，不同时运行其他 GPU 任务。安装的规则也会阻止本机其他使用同一 Miniconda Python 的程序联网，完成后可以精确撤销。

## 1. 安装精确范围的出站阻断规则

通过 Windows 开始菜单打开 PowerShell，选择“以管理员身份运行”。在这个管理员窗口执行：

```powershell
Set-Location -LiteralPath 'C:\Msc_DSML\NLP\hdc-moe-20261205'
$moePython = 'C:\Msc_DSML\NLP\hdc-latency-20261108\.venv\Scripts\python.exe'
& $moePython -X utf8 -m benchmarks.local_moe install-firewall
```

成功时显示 `Installed/verified Python outbound block rules` 及验证回执路径。规则名以 `HdcMoeOffline-20261205-` 开头，只覆盖 venv 和 Miniconda 本体的 `python.exe` / `pythonw.exe`。Miniconda 本体是已核实的实际进程映像。

脚本要求三个防火墙 profile 都启用且允许本地规则生效；不会替你改变组策略、关闭防火墙或降低执行策略。若此步骤报错，先停下，不启动训练。部分已创建的阻断规则可能仍保留，可以按第 5 步精确清理；不要随意删除系统其他规则。

## 2. 断开全部外部及虚拟 IP 网络

先完全退出 FlClash/VPN，关闭 Wi-Fi，拔掉网线，关闭 USB 网络共享。不要设置训练期间自动重新开启 Wi-Fi。为便于核实，这个方案连有 IP 的 WSL 虚拟接口也要求断开，而不尝试推断它是否能访问外网。

本次检查时，带 IP 的活动接口为 `FlClash`、`Wi-Fi` 和 `vEthernet (WSL (Hyper-V firewall))`。这不是断言代理导致了遥测，只是需要隔离的网络接口。

在普通 PowerShell 窗口查看当前仍活动的接口：

```powershell
Set-Location -LiteralPath 'C:\Msc_DSML\NLP\hdc-moe-20261205'
$moePython = 'C:\Msc_DSML\NLP\hdc-latency-20261108\.venv\Scripts\python.exe'
& $moePython -X utf8 -m benchmarks.local_moe inspect-network
```

目标输出是 `active_ip_interfaces: []`。如果退出 WSL 后仍显示上述 WSL 网卡，可以在第 1 步的管理员窗口临时禁用它：

```powershell
Disable-NetAdapter -Name 'vEthernet (WSL (Hyper-V firewall))' -Confirm:$false
```

这会暂时停止该 WSL 虚拟网络；只对本文件中本机已观察到的名称操作。若仍有其他活动接口，先确认名称和用途再通过系统网络设置禁用，不修改代理服务器地址来规避阻断。

## 3. 用普通终端开始正式训练

**使用普通 PowerShell，不要在管理员窗口训练模型。**入口会拒绝管理员 ML 运行。普通用户若没有读取防火墙的权限，入口要求最近 12 小时内的管理员验证回执，同时独立检查所有有 IP 的非 loopback 接口均已断开；没有回执或网络仍活动都会拒绝。

```powershell
Set-Location -LiteralPath 'C:\Msc_DSML\NLP\hdc-moe-20261205'
$moePython = 'C:\Msc_DSML\NLP\hdc-latency-20261108\.venv\Scripts\python.exe'
& $moePython -X utf8 -u -m benchmarks.local_moe train
```

先检查源码/配置和 7 个本地资产的 SHA-256，然后显示剩余 GPU 秒数。成功启动后每 50 步输出训练进度，各 epoch 保存 validation 指标、checkpoint、恢复状态。按既有 smoke 粗估，三个模型合计约一小时，实际以日志为准，不作耗时保证。

也可以一次顺序执行正式训练及现有推理评测，将上面最后一行的 `train` 改为 `all`。不要同时运行两条命令。推理代码尚未通过本机真实模型的完整 GPU 流程验证；如出现后端问题会停下，已完成训练结果保留。

**全过程保持断网。**网卡检查发生在每个阶段启动时，不是持续网络监控；入口不能阻止你手动重新联网或开启新网络。不要删除暂停文件，不要跳过隔离入口直接运行内部训练命令。

## 4. 正式训练完成后继续推理评测

若只执行了 `train`，保持同样的隔离条件，在普通窗口运行：

```powershell
& $moePython -X utf8 -u -m benchmarks.local_moe benchmark
```

该命令只有在正式 MoE validation 达到原定质量门槛后才运行：

- BF16 + SDPA，合理优化的 Dense/Narrow 对照；MoE loop、packed-loop、bmm、当前 GPU 可用的 grouped。
- 相同权重和固定路由 replay；实时路由另报误差和预测差异，不把不等价后端当同语义加速。
- B=1/8/32；三轮筛选、五轮确认；逐次延迟 CSV、P50/P95/P99、独立吞吐窗口、显存、矩阵形状 FLOPs 和专家负载。
- compute-all 与 valid-only 分开；valid-only 只省去后六层的 PAD FFN 行。另做动态 padding 和 FP32 eager 敏感性分析。

本地脚本不会自行扩大到四专家或最终 test。先取回 E2 的正式结果，再用剩余预算决定四专家 pilot、针对性的 Router/dispatch profiling 与优化；这能避免自动脚本在证据尚未审阅时盲目追加训练。

## 5. 完成、恢复网络及异常处理

等普通终端显示 `Requested phases finished. All child ML processes exited`，且训练/评测 Python 已结束，再恢复 Wi-Fi/VPN。若临时禁用了 WSL 接口，在管理员窗口恢复：

```powershell
Enable-NetAdapter -Name 'vEthernet (WSL (Hyper-V firewall))' -Confirm:$false
```

确认没有本项目 GPU 作业后，在管理员窗口撤销本项目自己的四条规则：

```powershell
Set-Location -LiteralPath 'C:\Msc_DSML\NLP\hdc-moe-20261205'
$moePython = 'C:\Msc_DSML\NLP\hdc-latency-20261108\.venv\Scripts\python.exe'
& $moePython -X utf8 -m benchmarks.local_moe remove-firewall
```

脚本不动其他防火墙规则，也不重置系统默认策略。原暂停记录仍保留，日后继续 GPU 工作仍要重新验证安全条件。

如果中途报错或按了 Ctrl+C，先确认 Python 已退出，再恢复网络；保留日志，不手动删除 `gpu_job_active.json`、改预算、改配置或反复重试。正常退出时预算会结算；强制结束可能留下 marker，需要结合 PID 和时间恢复。将错误末尾及本次阶段告诉我即可，不要粘贴密钥、Cookie 或未知请求正文。

训练与评测输出都在：

```text
C:\Msc_DSML\NLP\hdc-moe-20261205\outputs\moe_agnews_20261205\
```

其中 `selected_summary.json`、`selected/*/history.json`、`selected/*/best.pt`、`progress.jsonl`、`gpu_budget.json` 和 `inference/*_summary.json` 是下一轮分析入口。无需上传大权重，我会直接在现有工作目录读取。

当前已验证：8 项隔离逻辑检查、PowerShell 脚本语法、无 GPU 本地资产 preflight，以及真实联网主机被隔离检查拒绝（未导入 torch）；尚未验证：当前受限宿主不能执行的管理员防火墙安装，以及断网后的真实 GPU 完整流程。任何前置条件不满足都应该停下，不应据此放行未知通信。
