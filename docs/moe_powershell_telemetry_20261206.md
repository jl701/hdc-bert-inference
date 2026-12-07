# 运行终端遥测诊断 — 2026-12-06

## 已恢复：2026-12-06 20:54（上海时间）

用户完成官方遥测退出设置并重启本地连接后，新终端实测：

- 用户设置 `POWERSHELL_TELEMETRY_OPTOUT=1`。
- 当前进程继承 `POWERSHELL_TELEMETRY_OPTOUT=1`。
- `ApplicationInsightsTelemetry.CanSendTelemetry=False`。
- 专用 Python 的八项原生网络访问拒绝检查、运行时及本地资产校验通过。

在保留原审批机制的情况下，正式训练于 20:54 成功进入训练循环。
D1 已于 21:14 完成三个 epoch，按原规则选中第二轮（Validation Accuracy
95.05%）；之后正常进入 N1。后续模型与评测状态见执行日志及正式结果文件。
上述成功恢复支持本次环境修复有效，但不能反向证明此前被拒绝请求的完整
载荷或每一次中断的调用来源；没有获取、保存或上传这些未知载荷。

验证证据保存在 `outputs/moe_agnews_20261205/manual_isolation/` 的
`20261206T125240918158Z_process_isolation_verified.json` 和
`20261206T1253073982542Z_launcher_telemetry_disabled.json`。
原来的暂停记录、历史结果及操作日志均保留。以下保留恢复前的排查过程。

## 恢复前的排查记录

用户已成功安装专用 Python 的四条 WFP 规则，并完成八项原生 bind 拒绝检查。
普通用户复核通过；原来覆盖共享 Python 的四条 Windows 防火墙规则已清理。
安装回执中的实际子层优先级为 65534，确认了之前严格比较 65535 的校验问题。

在此基础上进行了一次受约束的正式训练启动，原有平台审批仍然生效。
该次启动被自动审批拒绝，首次明确给出目标域名：

`dc.services.visualstudio.com`

拒绝摘要表示训练命令触发了对该主机的 HTTPS 通信，载荷未确认无害，且用户未授权
未知外传。**没有继续重试，没有换工具、代理或入口执行被拒绝的训练。**
没有新的正式训练进度/checkpoint，没有活动 Python/GPU 任务标记，现有 GPU 账本
仍为 948.7654 秒，剩余 20,651.2346 秒。不能将本次尝试当作训练结果。

## 本地只读证据

| 项目 | 实际观察 |
| --- | --- |
| 执行工具终端 | PowerShell Core 7.6.9 |
| 可执行文件 | `C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1123-915-0_26.1123.915.0_x64__3k8sg7r9htsxt/dependencies/native/powershell/pwsh.exe` |
| 官方遥测开关，进程/用户/机器范围 | `POWERSHELL_TELEMETRY_OPTOUT` 均未设置 |
| 遥测类公共状态 | `Microsoft.PowerShell.Telemetry.ApplicationInsightsTelemetry.CanSendTelemetry = True` |
| 现有客户端 SDK | `Microsoft.ApplicationInsights`，程序集版本 `2.23.0.29` |
| 现有客户端发送目标 | `https://dc.services.visualstudio.com/v2/track` |

上表通过读取现有进程的版本、公共属性和既有客户端配置得到，没有调用 TrackEvent、
Flush 或发送测试请求，没有读取或输出用户/会话唯一标识。

PowerShell 位于受保护 Python 进程之外，Python 应用身份过滤器不约束它。
当前终端实际启用的遥测客户端目标，与审批给出的目标完全相同，是很强的来源证据。
不过审批没有提供被拒请求的进程 ID、调用栈、完整 URL 或正文，因此仍不能把此次
具体请求的载荷或所有前两次拒绝事件完全归因到 PowerShell。

## 内容与时间差异能解释到什么程度

微软文档及 PowerShell 官方源码说明，它的遥测包含操作系统/PowerShell/SDK 版本、
启动参数名称（不包含参数值）、安装渠道、执行策略，以及随机用户/会话标识等。
会话期间还可能报告微软模块、实验功能和调用计数。官方源码使用
`ConsoleHostStartup` 等事件，并使用常规批处理遥测通道。

这些是公开的实现范围，不是对被拒请求正文的抓包结论，不能断言该次正文完全等同。
发送时机及进程存活时间可以解释短命令与长任务表现不同的可能性；为什么 pilot
完成而正式训练被拒，仍缺少逐次调用栈和网络记录，不能把时机推测当成已证实事实。

## 官方解决方式与目前权限边界

官方环境开关必须在 PowerShell **启动之前**生效：

```powershell
[Environment]::SetEnvironmentVariable('POWERSHELL_TELEMETRY_OPTOUT','1','User')
```

我尝试设置这个用户级开关，托管环境返回 `Requested registry access is not allowed`。
设置后回读仍为空，说明修改没有成功。没有修改代理、审批、执行策略或其他遥测配置。
工具环境也不支持选择系统 Windows PowerShell 5.1 作为执行 shell；只读尝试返回
`only supports powershell`，未通过这个路径运行训练。

因此需要用户在本机已有的 PowerShell 窗口执行上述一行。它通常不输出文字。
随后先回读用户设置及新工具进程环境；若父级本地运行程序仍保留旧环境，需重新启动
本地连接程序后才会继承新值。重启前需处理其他依赖同一本地运行程序的活动任务。

恢复训练之前必须确认：

1. 新执行终端继承 `POWERSHELL_TELEMETRY_OPTOUT=1`。
2. 该终端的 `ApplicationInsightsTelemetry.CanSendTelemetry` 实际为 False。
3. 专用 Python 的原有原生阻断、安装回执、源代码/资源校验仍通过。
4. 通过原有平台审批执行；如再次拒绝，停止，不继续更换方式。

启动器已增加缺少官方遥测 opt-out 时拒绝 GPU 启动的检查。单独在已启动终端内设置
环境变量不能作为遥测已关闭的证据，必须同时检查上述公共运行状态。

## 官方依据

- [PowerShell 7.6 about_Telemetry](https://learn.microsoft.com/en-us/powershell/module/microsoft.powershell.core/about/about_telemetry?view=powershell-7.6)
- [PowerShell 环境变量](https://learn.microsoft.com/en-us/powershell/module/microsoft.powershell.core/about/about_environment_variables?view=powershell-7.6)
- [PowerShell 官方遥测源码](https://github.com/PowerShell/PowerShell/blob/master/src/System.Management.Automation/utils/Telemetry.cs)
- [Azure Monitor 网络端点](https://learn.microsoft.com/en-us/azure/azure-monitor/fundamentals/azure-monitor-network-access)
