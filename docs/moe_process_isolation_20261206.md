# MoE 进程隔离准备记录 — 2026-12-06

## 当前结论

已准备更窄的本地隔离方案：为项目建立专用 Python 原生执行文件，
仅对这个执行文件安装 Windows Filtering Platform（WFP）连接阻断规则。
电脑、ChatGPT 和其他项目可以保持联网。**管理员安装及普通用户原生阻断复核现已完成，
旧共享 Python 规则已清理。** 随后的正式启动仍被平台拒绝，明确目标是
`dc.services.visualstudio.com`。当前执行终端自身启用了相同目标的 Application Insights
遥测；正式训练暂停，下一步见 [运行终端遥测诊断](moe_powershell_telemetry_20261206.md)。

本日后续更新：用户的管理员命令已执行到事务提交后的子层校验，但返回
`Project WFP sublayer ownership mismatch`。原错误没有保留字段差异，尚不能确定
现场具体哪个属性触发了它。已确认代码错误地把请求优先级当作不变的身份属性；
Microsoft 官方示例说明 BFE 可分配邻近的可用优先级。现保留实际返回值，仍严格
校验标识、名称、程序描述、持久标志、应用条件和 Block 动作。

现有规则下的普通用户本机检查已显示：专用 Python 的 IPv4/IPv6 TCP connect
均返回 10013；UDP send 返回 0，但临时监听端在 0.3 秒内未收到数据报。这支持
规则至少部分生效，不足以将 UDP 超时单独作为安全证明。当前版本增加应用范围相同
的网络资源分配阻断，通过实际 bind 拒绝验证，未降低证据要求。

原始自动审批只报告未获授权的遥测出站通信，未给出目标地址、组件或载荷。
本轮调查仍未识别该通信。不能据此宣称 MoE、PyTorch、Hugging Face 或代理
已经实际发送了训练数据，也不能保证新隔离完成后平台审批一定允许训练。

## 为什么调整之前的处理

- 之前的四条 Windows 防火墙规则已成功安装，但包含共享 Miniconda Python，
  因而可能影响使用同一解释器的其他项目。恢复这些项目的连接应撤销本项目创建的
  精确规则，不能关闭全局防火墙。
- 原 Python 能连接临时本机监听端口，仅证明 loopback 可用，不证明发生外部泄漏。
  要求整台电脑断网是过度保守的备选方式，不是本实验的技术需要。
- 当前环境存在 Codex 管理的本机 HTTP/SOCKS 代理。它们可能属于平台的网络控制路径。
  本方案保留代理、审批和沙箱设置，不清除代理变量、不切换到未经审查的外部通道。
- 现有 CPU 导入检查没有发现活跃 HF 遥测线程；Python socket 阻断日志没有提供原始
  拒绝的目标信息。可读取日志中也未找到该事件的可归因细节，这不是完整的网络审计。

## 具体实现及边界

`benchmarks/moe_process_setup.py prepare` 已将现有 Python 的六个本地二进制文件
逐字节复制至 `outputs/moe_agnews_20261205/process_runtime/`，记录 SHA-256。
没有下载安装新依赖。显式 `python313._pth` 指向现有标准库、依赖包及项目目录，
不执行 `.pth` 和 `sitecustomize` 启动代码。`moe_process_entry.py` 仅添加原环境
的本地 DLL 搜索目录，不修改全局 PATH。

WFP 规则有一个且仅一个应用身份条件，固定为该目录下的 `python.exe`。
IPv4 与 IPv6 各保留一条连接阻断，并各增加一条资源分配阻断，共四条。
不限定地址、端口或协议，包括 loopback。资源分配层覆盖显式、隐式 bind，
限制该执行文件分配 IP 网络端口。
过滤器通过 Windows 内置 API 安装，无需安装驱动。操作采用事务；若创建失败则撤销
该事务。读取已有同名对象时必须匹配应用身份、所有权、动作和作用层。
不会创建允许联网的规则或修改其他程序的过滤器。

安装后，子进程使用这个原生执行文件，在未安装 Python socket hook 的情况下，
执行 IPv4/IPv6 × TCP/UDP × 本机地址/通配地址八项 bind 检查。
检查不使用 DNS、不连接外部地址、不发送任何数据包。只有八项均返回 Windows
`WSAEACCES / 10013` 才认可系统实际拒绝网络端口分配；超时、连接拒绝等不算通过。

只有新阻断检查全部通过，才调用已有的精确名称、组名、程序路径校验，移除原来的
`HDC-MoE-20261205-Offline` 四条共享 Python 规则。失败则保留旧规则和训练暂停状态。
专用程序的 WFP 过滤器是持久的，实验结束后需要显式移除。

这些过滤器约束指定 Python 程序，不代表整台主机或其他服务已经隔离。
后续启动器必须继续使用官方禁用遥测设置、Python socket 拦截、本地资源校验、
普通用户运行及原有平台审批。如果通信来自其他组件，或审批仍拒绝，继续停止并报告。

## 已完成的验证

1. 17 项 CPU 回归测试通过，覆盖 WFP 数据结构布局、精确程序范围、原子事务失败处理、
   权限检查、八项真实拒绝证据要求，以及新隔离失败时保留旧规则。
   增补系统分配优先级、已有连接规则保留、错误回执及 System32 目录启动的测试。
   测试未安装真实过滤器。
2. 通过 Windows 本地 API 成功取得专用程序的应用身份，验证路径匹配。
   没有打开 WFP 管理会话或改变系统配置。
3. 原安装前的四项本机操作均返回成功，但当时没有检查 UDP 实际送达，不能声称四项
   连接都建立成功。后续原生 bind 基线八项均获允许，已保存为
   `manual_isolation/20261206T103008659345Z_native_bind_before_update.json`。
   后续管理员已安装新资源分配规则，普通用户的八项实际拒绝全部通过；回执为
   `manual_isolation/20261206T103720130540Z_process_isolation_verified.json`。
   这一证据只约束指定 Python，不代表外层 PowerShell 的遥测已关闭。
4. 专用程序成功导入现有训练模块及依赖：torch `2.10.0+cu128`、transformers
   `4.57.6`、huggingface_hub `0.36.0`。`cuda_initialized=false`，
   未加载权重、未调用训练入口，GPU 预算未增加。
5. 已批准的配置、训练源文件及本地模型/数据文件校验通过，9 项资源齐备。
   GPU 剩余预算为 20,651.2346 秒（约 5.74 小时）。本次未重复 pilot、模型正确性
   测试或进行 Test Set 调参。

## 已完成的管理员安装步骤（参考）

本机已经完成本节，无需重复安装。当前待处理的是上面链接中的 PowerShell 官方开关。

当前托管会话无法修改 Windows 过滤策略；此前请求提升权限已被执行平台拒绝。
不能使用其他工具替代执行被拒绝的提权操作。请在电脑上的**管理员 PowerShell**执行：

```powershell
& 'C:\Msc_DSML\NLP\hdc-latency-20261108\.venv\Scripts\python.exe' -X utf8 'C:\Msc_DSML\NLP\hdc-moe-20261205\moe_network_setup.py' install
```

这个绝对文件入口可从任何工作目录运行，无需先输入 Set-Location。
命令只安装、验证隔离，并在成功后清理旧规则，不启动训练，不要求断开 Wi-Fi。
已有且身份一致的连接规则会保留，只补充缺失规则。
预期输出中三个字段为：

```json
{
  "installed": true,
  "native_probe_passed": true,
  "training_started": false
}
```

同时输出 `receipt` 与 `shared_rule_cleanup_receipt` 路径，记录在项目现有
`outputs/moe_agnews_20261205/manual_isolation/` 下，不覆盖历史记录。
若命令报错，会尝试自动保存 `*_process_setup_error.json`，其中包含实际字段差异。
保留错误和回执，不反复重试，不启动 GPU。

回执检查、普通用户验证和受约束的启动入口已经完成。原 `execution_blocked.json`
继续保留，旧启动入口仍受保护；新入口也要求外层 PowerShell 官方遥测开关已生效。

## 实验结束后的移除

确认没有本项目 GPU 任务运行后，在管理员终端执行：

```powershell
& 'C:\Msc_DSML\NLP\hdc-latency-20261108\.venv\Scripts\python.exe' -X utf8 'C:\Msc_DSML\NLP\hdc-moe-20261205\moe_network_setup.py' remove
```

仅移除本项目精确标识的 WFP 过滤器与子层，不修改全局防火墙或其他规则。
该命令本身不会恢复任何训练入口。

## API 依据

- Microsoft: [FWPM_FILTER0](https://learn.microsoft.com/en-us/windows/win32/api/fwpmtypes/ns-fwpmtypes-fwpm_filter0)
- Microsoft: [FwpmFilterAdd0](https://learn.microsoft.com/en-us/windows/win32/api/fwpmu/nf-fwpmu-fwpmfilteradd0)
- Microsoft: [FwpmTransactionBegin0](https://learn.microsoft.com/en-us/windows/win32/api/fwpmu/nf-fwpmu-fwpmtransactionbegin0)
- Microsoft: [Installing a Provider](https://learn.microsoft.com/en-us/windows/win32/fwp/installing-a-provider) — BFE 分配邻近可用优先级。
- Microsoft: [ALE Layers](https://learn.microsoft.com/en-us/windows/win32/fwp/ale-layers) — 资源分配层匹配显式及隐式 bind。
- Microsoft: [sendto](https://learn.microsoft.com/en-us/windows/win32/api/winsock2/nf-winsock2-sendto) — 调用成功不代表数据送达。
- Microsoft Windows SDK: `microsoft/win32metadata` 中的 `fwpmu.h`、`fwpmtypes.h`、`fwptypes.h`，
  用于核对 GUID、数据类型与结构布局。
