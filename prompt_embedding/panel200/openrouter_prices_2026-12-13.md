# Arena 200 题的跨模型价格对照

2026-12-13　·　42 个模型　·　OpenRouter 公开报价　·　美元

每个模型对同一批 200 道题各评一次。下表以每轮 50 万输入和 2 万计费输出 token 估算，含量表与格式说明。单价按百万 token 标示。每轮费用等于 0.5 × 输入单价 + 0.02 × 输出单价。沿用[原实验计划](cross_family_plan.md)的上下界，低情景为 40 万输入和 1 万输出，高情景为 60 万输入和 4 万输出。详见[含三个用量情景的 CSV](openrouter_prices_2026-12-13.csv)。

- 每款模型按上述中间情景在同一端点合算输入与输出，选择本次查询中总价最低的可用端点。包含 Spot、Flex 和限时折扣，不含另列的 Batch 模型。按标价估算，无缓存折扣、重试及充值费用。实际以当时能访问的端点和账单为准。
- 公开列使用各模型可用的公开端点。筛选列要求在 [OpenRouter 零数据保留端点清单](https://openrouter.ai/api/v1/endpoints/zdr) 中、支持结构化输出并且 `safety_retention=false`。这是本次保守筛选规则，带有[安全审查留存标记](https://openrouter.ai/blog/introducing-safety-retention/)的端点单列。横线表示本次没有查到符合以上条件的报价。此清单不表示已用具体账户验证。
- 以下名称链接至模型页，CSV 包含逐模型端点报价来源。模型页首页标价可能不同于所选端点。所有数字来自公开查询，没有发送题面或调用推理。

## 一　符合本次评分条件的报价

按筛选后 200 题的价格排序。最右列为筛选后端点。

| 模型 | 公开输入/输出 | 公开 200 题 | 筛选后输入/输出 | 筛选后 200 题 | 所选服务商端点 |
|---|---:|---:|---:|---:|---|
| [Upstage: Solar Mini 4.5](https://openrouter.ai/upstage/solar-mini-4-5) | 0.01/0.04 | 0.0058 | 0.01/0.04 | 0.0058 | `upstage/zdr` |
| [NVIDIA: Nemotron 3.5 Lightning](https://openrouter.ai/nvidia/nemotron-3.5-lightning) | 0.02/0.096 | 0.0119 | 0.025/0.1 | 0.0145 | `fireworks/spot` |
| [DeepSeek: DeepSeek V4.1 Flash 1017](https://openrouter.ai/deepseek/deepseek-v4.1-flash-1017) | 0.026/0.26 | 0.0182 | 0.026/0.26 | 0.0182 | `sail-research/fp4/us` |
| [Qwen: Qwen4 35B A3B](https://openrouter.ai/qwen/qwen4-35b-a3b) | 0.024/0.144 | 0.0149 | 0.03/0.18 | 0.0186 | `primeintellect/flex` |
| [Z.ai: GLM 5.3 Flash](https://openrouter.ai/z-ai/glm-5.3-flash) | 0.0356/0.0784 | 0.0194 | 0.0356/0.0784 | 0.0194 | `relace/fp4` |
| [Tencent: Hy4 flash](https://openrouter.ai/tencent/hy4-flash) | 0.035/0.1405 | 0.0203 | 0.035/0.1405 | 0.0203 | `fireworks/spot` |
| [Thinking Machines: Inkling 2 Mini](https://openrouter.ai/thinkingmachines/inkling-2-mini) | 0.0241/0.0965 | 0.014 | 0.0375/0.15 | 0.0217 | `primeintellect/flex` |
| [Microsoft: Phi 4](https://openrouter.ai/microsoft/phi-4) | 0.056/0.112 | 0.0302 | 0.056/0.112 | 0.0302 | `deepinfra/bf16/flex` |
| [Mistral: Mistral Small 3.2 24B](https://openrouter.ai/mistralai/mistral-small-3.2-24b-instruct) | 0.06/0.16 | 0.0332 | 0.06/0.16 | 0.0332 | `deepinfra/fp8/flex` |
| [Google: Gemma 4 26B A4B](https://openrouter.ai/google/gemma-4-26b-a4b-it) | 0.032/0.117 | 0.0183 | 0.0675/0.2025 | 0.0378 | `nextbit/fp4` |
| [Meta: Llama 4 Scout](https://openrouter.ai/meta-llama/llama-4-scout) | 0.08/0.24 | 0.0448 | 0.08/0.24 | 0.0448 | `deepinfra/fp8/flex` |
| [Google: Gemma 4 31B](https://openrouter.ai/google/gemma-4-31b-it) | 0.096/0.296 | 0.0539 | 0.1/0.34 | 0.0568 | `coreweave/fp4` |
| [Anthropic: Claude Haiku 5.5](https://openrouter.ai/anthropic/claude-haiku-5.5) | 0.1/0.5 | 0.06 | 0.1/0.5 | 0.06 | `google-vertex/global` |
| [OpenAI: GPT-6 Luna](https://openrouter.ai/openai/gpt-6-luna) | 0.05/0.25 | 0.03 | 0.1/0.5 | 0.06 | `azure` |
| [MiniMax: MiniMax M3.1 Flash](https://openrouter.ai/minimax/minimax-m3.1-flash) | 0.12/0.52 | 0.0704 | 0.12/0.52 | 0.0704 | `doubleword/nvfp4` |
| [Mistral: Mistral Small 4](https://openrouter.ai/mistralai/mistral-small-2603) | 0.15/0.6 | 0.087 | 0.15/0.6 | 0.087 | `mistral/zdr` |
| [OpenAI: GPT-5.6 Luna](https://openrouter.ai/openai/gpt-5.6-luna) | 0.1/0.6 | 0.062 | 0.2/1.2 | 0.124 | `azure` |
| [Xiaomi: MiMo-V2.6-Flash](https://openrouter.ai/xiaomi/mimo-v2.6-flash) | 0.14/0.28 | 0.0756 | 0.25/0.27 | 0.1304 | `makora/fp8` |
| [MoonshotAI: Kimi K3.1 Pro](https://openrouter.ai/moonshotai/kimi-k3.1-pro) | 0.253/8.1 | 0.2885 | 0.253/8.1 | 0.2885 | `wafer/us` |
| [MoonshotAI: Kimi K2.6](https://openrouter.ai/moonshotai/kimi-k2.6) | 0.57/2.4 | 0.333 | 0.57/2.4 | 0.333 | `digitalocean` |
| [Mistral: Mistral Large 4](https://openrouter.ai/mistralai/mistral-large-4-0) | 0.7/2.1 | 0.392 | 0.7/2.1 | 0.392 | `mistral/zdr` |
| [StepFun: Step 5](https://openrouter.ai/stepfun/step-5) | 1/2.7 | 0.554 | 1/2.7 | 0.554 | `together` |
| [SpaceXSI: Grok 4.3](https://openrouter.ai/x-ai/grok-4.3) | 1.25/2.5 | 0.675 | 1.25/2.5 | 0.675 | `xai/zdr` |
| [SpaceXSI: Grok 4.7](https://openrouter.ai/x-ai/grok-4.7) | 2/6 | 1.12 | 2/6 | 1.12 | `google-vertex/global` |
| [Anthropic: Claude Sonnet 5.5](https://openrouter.ai/anthropic/claude-sonnet-5.5) | 2/10 | 1.2 | 2/10 | 1.2 | `google-vertex/global` |
| [Anthropic: Claude Opus 5.5](https://openrouter.ai/anthropic/claude-opus-5.5) | 4/20 | 2.4 | 4/20 | 2.4 | `google-vertex/global` |

## 二　仅供价格参考

这些模型最右列为公开报价端点。未找到同时符合筛选条件的报价。Meta 的免费模型还受[账户请求限额](https://openrouter.ai/collections/free-models)影响。

| 模型 | 公开输入/输出 | 公开 200 题 | 筛选后输入/输出 | 筛选后 200 题 | 所选服务商端点 |
|---|---:|---:|---:|---:|---|
| [Meta: Muse Ember 1.1 (free)](https://openrouter.ai/meta/muse-ember-1.1:free) | 0/0 | 0 | — | — | `google-vertex/global` |
| [inclusionAI: Ling 3.0 Flash](https://openrouter.ai/inclusionai/ling-3.0-flash) | 0.021/0.063 | 0.0118 | — | — | `antdigital/fp8` |
| [Google: Gemini 2.5 Flash Lite](https://openrouter.ai/google/gemini-2.5-flash-lite) | 0.05/0.2 | 0.029 | — | — | `google-ai-studio/flex` |
| [Meta: Muse Ember](https://openrouter.ai/meta/muse-ember) | 0.1/0.5 | 0.06 | — | — | `google-vertex/global` |
| [Google: Gemini 3.1 Flash Lite](https://openrouter.ai/google/gemini-3.1-flash-lite) | 0.125/0.75 | 0.0775 | — | — | `google-ai-studio/flex` |
| [Google: Gemini 3.5 Flash Lite](https://openrouter.ai/google/gemini-3.5-flash-lite) | 0.15/1.25 | 0.1 | — | — | `google-vertex/global/flex` |
| [Baidu: ERNIE-5.5-Flash-Preview](https://openrouter.ai/baidu/ernie-5.5-flash-preview) | 0.28/1.13 | 0.1626 | — | — | `baidu` |
| [Amazon: Nova 2 Lite](https://openrouter.ai/amazon/nova-2-lite-v1) | 0.33/2.75 | 0.22 | — | — | `amazon-bedrock` |
| [Google: Gemini 3.8 Flash](https://openrouter.ai/google/gemini-3.8-flash) | 0.375/1.875 | 0.225 | — | — | `google-ai-studio/flex` |
| [ByteDance Seed: Seed 2.1 Turbo](https://openrouter.ai/bytedance-seed/seed-2-1-turbo) | 0.5/2.5 | 0.3 | — | — | `seed/fp8` |
| [Google: Gemini 4 Hydrogen](https://openrouter.ai/google/gemini-4-hydrogen) | 0.75/3.75 | 0.45 | — | — | `google-ai-studio/flex` |
| [MiniMax: MiniMax M4](https://openrouter.ai/minimax/minimax-m4) | 0.8/3.1 | 0.462 | — | — | `minimax` |
| [Google: Gemini 4 Neon](https://openrouter.ai/google/gemini-4-neon) | 1.5/7.5 | 0.9 | — | — | `google-ai-studio/flex` |
| [OpenAI: GPT-6.2 Sol](https://openrouter.ai/openai/gpt-6.2-sol) | 2/10 | 1.2 | — | — | `google-vertex/global` |
| [OpenAI: GPT-6.3 Astra](https://openrouter.ai/openai/gpt-6.3-astra) | 8/40 | 4.8 | — | — | `amazon-bedrock/global` |
| [Anthropic: Claude Fable 5.2](https://openrouter.ai/anthropic/claude-fable-5.2) | 8/40 | 4.8 | — | — | `google-vertex/global` |

## 三　套餐估算

| 方案 | 低用量 | 中间用量 | 高用量 |
|---|---:|---:|---:|
| 原计划三家 | 0.0418 | 0.0562 | 0.0757 |
| 原三家加 Claude Haiku 5.5 | 0.0868 | 0.1162 | 0.1557 |
| 原三家加 Solar、Nemotron、Haiku | 0.1022 | 0.1365 | 0.1823 |
| DeepSeek、Qwen、Claude Haiku 5.5 | 0.0718 | 0.0968 | 0.1312 |

原三家指 DeepSeek V4.1 Flash 1017、Qwen4 35B A3B 和 GLM 5.3 Flash。若以 5,000 道题粗估，同样的题长和评分方式下，将上表乘 25。模型名单与预算仍待选定。
