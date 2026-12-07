# vLLM 分类适配调查：2026-12-07

本轮仅完成官方源码调查和可供 Linux 环境继续执行的适配代码，**尚未成功运行
vLLM 模型或服务**。当前原生 Windows 不属于官方 GPU 支持平台，工作区的 WSL
查询返回 `Wsl/E_ACCESSDENIED`；未修改系统、未安装 Linux/vLLM，未消耗 GPU 作业预算。
CPU-only 测试 6 项通过（配置拒绝规则、启动参数、HTTP 原始 logits/顺序、数值辅助、
Windows 执行拒绝、语法解析）；这些测试不构成 vLLM 模型等价性证据。

## 已核实的接口与模型差异

| 项目 | 官方行为 / 本项目处理 |
| --- | --- |
| 运行环境 | 官方 GPU 安装指南要求 Linux；Windows 可使用兼容 WSL，当前会话无法访问 |
| 分类接口 | Pooling Runner；离线 `LLM.classify`，在线 `POST /classify`，是 encoder 文本分类 |
| BERT 支持 | `BertForSequenceClassification` 有原生实现，包含 BERT dense+tanh pooler |
| 本地 D1 | 现有 `MoEBert.forward` 直接对最后层 CLS 做线性分类，没有 pooler；普通改名导出会改变数学语义 |
| 适配方式 | 外部 `HdcBertForSequenceClassification` 插件，复用原生 `BertModel`、classifier、CLS classification pooler，省去不存在的 dense+tanh |
| N1 / MoE | 本适配器明确拒绝；N1 后六层宽度异构，MoE 权重与标准 BERT FFN 不同 |
| 精度 | pooling 的 head 默认 FP32；设置 `head_dtype="model"` 才能与本项目 BF16 全模型口径对应 |
| 输出 | 四分类 `single_label_classification` + `use_activation=true` 为 softmax；false 时返回原始 logits，JSON 字段仍为 `probs` |
| 输入 / PAD | 使用原始 mask 去 PAD 的 token IDs，保留 CLS/SEP；不把 PAD 当成真实 token，不重复添加特殊 token |
| 遥测 | 官方 `VLLM_NO_USAGE_STATS=1` / `DO_NOT_TRACK=1`；另设 HF 离线标志。实际执行脚本还要求 Linux 原生仅 loopback 网络隔离 |

源码检查固定于 **vLLM v0.33.0**，避免将未来变化的 `stable` 页面视为永久接口承诺。
`BertModel` 的 FFN `gelu` 使用 exact GELU；插件保持模型权重和此激活语义。GPU kernel
融合、QKV 打包、BF16舍入及去 PAD 仍可能导致数值变化，必须实测，不能从源码推导
“logits 完全相同”。

## 交付与继续执行条件

`vllm_stage2/` 包含外部模型插件、配置校验、Linux 隔离运行入口、分类正确性和并发
HTTP 客户端、CPU contract tests，以及具体导出协议。入口默认 dry-run；实际运行
须有可访问的 Linux CUDA 环境、完整本地依赖/模型、仅 loopback 的独立网络 namespace、
原预算账本和剩余预算。Windows 的 WFP 规则不会自动保护 WSL；脚本没有移除现有保护。

建议继续顺序：先核实本地模型加载与完整 validation，再比较 Eager/可用优化执行、
不同并发和请求批量。客户端完整 validation 要求 **0 个预测分歧**，使用原 BF16
logit 容差 `atol=0.05, rtol=0.02`；HTTP 概率另行验证。条件未通过时不测速。
性能目标仍沿用项目的 5% 改善门槛和多轮重复，单次客户端输出不能单独构成通过证据。

vLLM 可能通过请求调度和可变长批量执行降低 PAD 开销；不能把这些收益都归因于引擎，
需与 PyTorch 相同精度、同权重、相同长度策略对照。客户端 token-ID 请求不包含
tokenization。请求排队、GPU model 时间未由该 API 直接提供，代码记录为缺测。

**当前适合写入证据清单：**“发现并处理 Dense D1 与标准 BERT pooler 的语义不兼容，
准备外部 vLLM 分类适配器，完成 CPU contract 检查”。**当前不适合宣称：**已部署
vLLM、vLLM 加速、PagedAttention/KV Cache/Speculative Decoding 成果。

## 官方来源

以下页面与源码在本轮直接读取；本地未安装对应运行时。

- [GPU 安装与 Windows/WSL 限制](https://docs.vllm.ai/en/v0.33.0/getting_started/installation/gpu/)
- [分类接口与 activation 语义](https://docs.vllm.ai/en/v0.33.0/models/pooling_models/classify/)
- [官方插件注册机制](https://docs.vllm.ai/en/stable/design/plugin_system/)
- [官方遥测退出方法](https://docs.vllm.ai/en/stable/usage/usage_stats/)
- [BERT encoder / dense+tanh pooler / classifier 源码](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/model_executor/models/bert.py)
- [classification pooler 构造](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/model_executor/layers/pooler/seqwise/poolers.py)
- [softmax / sigmoid 激活实现](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/model_executor/layers/pooler/activations.py)
- [HTTP 分类响应协议](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/entrypoints/pooling/classify/protocol.py)
- [head dtype 配置说明](https://docs.vllm.ai/en/v0.33.0/api/vllm/config/model/)
