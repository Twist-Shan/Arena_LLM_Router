# 从首条请求得到可解释的需求评分

> [项目首页](../README.md) · [报告源码](report/) · [公开汇总结果](report/snapshot/)
>
> 这里保留了各轮实验记录，包括早期尝试。下文和各实验目录中的 `local/` 路径指运行脚本后在本机生成的文件。公开快照只包含重建报告和核对主要表格所需的汇总结果。

**25 款模型的互补性与路由收益**　[理论、验证与部署建议](complementarity/README.md) · 预测互补性热图 · 留出人类投票热图 · [300 对完整数据](report/snapshot/complementarity/pairs.csv)

**最优与自适应抽样**　[分布推导与模拟](adaptive/README.md) · [方差和检出率](report/snapshot/adaptive/comparison.png) · 六档结果 · 同一批票交叉评估

**固定 9,362 票比较四种配对机制**　[仿真报告](pairing/README.md) · [功效和检出门槛](report/snapshot/pairing/power.png) · 偏差、方差与覆盖率 · 六档数据

**路由收益的统计功效**　[Arena 配对仿真与检出门槛](power/README.md) · [功效曲线](report/snapshot/power/power.png) · 六档结果 · 样本量估算

**比较三种题面表示**　[固定 Log-loss 和调用比例的实验](representations/README.md) · Pareto 前沿和置信区间 · [两两比较](report/snapshot/representations/differences.png) · [同预算增益](report/snapshot/representations/gains.csv)

**比较三种训练目标**　[固定调用比例下的 Log-loss、Ranking Loss 和 Policy Value](objectives/README.md) · Pareto 前沿和置信区间 · [逐对差值](report/snapshot/objectives/differences.png) · [汇总](report/snapshot/objectives/gains.csv)

**固定模型调用比例**　[十维表示的分配收益](assignment/README.md) · [前沿与配对区间](report/snapshot/assignment/frontier.png) · 完整题面表示对照 · [增益表](report/snapshot/assignment/gains.csv)

**人类偏好离线评估**　[五折交叉拟合、IPS 和 DR](ope/README.md) · [三种策略及配对增益](report/snapshot/ope/comparison.png) · [经验 Pareto 前沿](report/snapshot/ope/pareto.png) · [差值与区间](report/snapshot/ope/contrasts.csv)

**同预算路由**　[成本与预测胜率前沿](cost_frontier/README.md) · 交互图与调用比例 · [三种策略](report/snapshot/cost_frontier/frontier.png) · 人类投票核查

**个性化路由与全局第一**　[Prompt 信息和选模收益](personalization/README.md) · [结果图](report/snapshot/personalization/summary.png) · 每题的两种选择与直接投票覆盖

**逐维区分度**　[用 Human Preference 学习逐维权重并比较路由](axis_scale/README.md) · [结果图](report/snapshot/axis_scale/comparison.png) · 改选明细 · 损失与区间

**首问区分度**　[用 Human Preference 调整预测胜率](discrimination/README.md) · 损失对照图 · 配对比较 · 逐题系数

**全量训练集**　[29,951 道首问的 Raw Mean 与 Rank-based](panel_all/README.md) · [学习曲线](report/snapshot/panel_all/curve.png) · 逐点损失与区间 · 样本量之间的比较 · 两套十维表示

**三模型学习曲线**　[5,000 题上比较 Raw Mean 和 Rank-based](panel5000/README.md) · 学习曲线 · 逐点数据与区间

**跨家族盲评**　[200 题、8 个模型、每模型 5 轮](panel8/README.md) · 一致性与 Log-loss · 十维均值 · 20 道人工复核题

**多模型盲评**　[200 题、3 个模型、每模型 3 轮](panel200/README.md) · 一致性与 Log-loss · 20 道分歧样本

**完整开发集实验**　[5,000 道训练首问与 3,610 道开发首问](coverage_full/README.md) · [学习曲线与差值区间](report/snapshot/coverage_full/learning_curve.png) · 8,610 题评分

**扩大标注实验**　[1,000 道训练首问与 300 道验证首问](coverage_pilot/README.md) · 学习曲线 · 评分文件

**必要性与难度**　100 题逐题评分 · [三种表示的 Log-loss 比较](difficulty_pilot/README.md) · 原始难度与汇总分

**十维量表 v0.2**　[开发集 Log-loss 对照与复现](logloss_pilot/README.md) · 20 题人工盲标 · [评分说明](logloss_pilot/HUMAN.md)。此版本采用 0 至 4 分，信息不足选“?”。下文的七项量表和校准页保留为 v0.1 记录。

已完成 [Arena 标签对照与开发集检验](arena_comparison.md)。保留原始七项为离线基线，另用数学、创意写作和指令遵循分做增量对照。现有代码标签可能用到回答，排除在首次路由特征之外。

**研究问题**　只读用户最初的请求，能否稳定判断完成任务所需的各项能力？这些评分能否在已有语义向量的基础上，进一步预测 Arena 用户会选哪款模型？

用户偏好直接取自 [Arena Human Preference 140K](https://huggingface.co/datasets/lmarena-ai/arena-human-preference-140k)。LLM 和人工评审负责给请求打分。整个标注过程都看不到候选模型、回答、后续对话和投票。Arena 曾用 [LLM 标记问题要求并保留人类投票](https://arena.ai/blog/hard-prompts)，本项目拟检验分项需求评分能带来多少额外信息。

**本地入口**　先用 20 条校准题 讨论评分规则。规则冻结后，再用 100 条独立盲标题 评价一致性。两批均为真实用户请求，可能含个人信息或敏感内容，仅限本地使用。先独立标注，再查看 LLM 单次试标记录。

## 1. 一条请求如何打分

每项只问一个问题。**如果去掉这项能力，还能按用户的要求完成任务吗？** 0 为无需此项，1 为有辅助作用，2 为完成任务必需。缺少上下文且无法判断时记为 null。多项可以同时为 2。评分衡量需求的重要性，任务难度另行研究。

| 维度 | 2 分的典型情况 | 容易混淆的情况 |
|---|---|---|
| 事实与领域知识 | 需要题面外的专业知识或具体事实 | 材料已给出全部事实，可能只需提取 |
| 推理与计算 | 求解、推导、诊断或制定方案 | 翻译数学证明通常无需重新推导 |
| 代码与实现 | 交付或修复可执行代码、命令、查询 | 询问编辑器快捷键只需要软件知识 |
| 忠实处理材料 | 保持原意的翻译、摘要、提取、改写 | 数学题带条件不自动算材料处理 |
| 讲解与受众适配 | 教学、解释原理或适配指定读者 | 只要求一个结果时通常为 0 |
| 创意与文风 | 原创构思、写诗或指定叙事风格 | 常规措辞润色通常为 1 |
| 额外输出约束 | 明确的字数、结构、禁用词或机器可读格式 | 仅指定翻译目标语言不重复计分 |

[完整规则](rubric.json) 为 v0.1。以表中顺序表示，以下为校准样本的单次示范评分，题意经过简写。

| 题意 | 向量 | 依据 |
|---|---|---|
| 介绍社会选择理论 | (2, 0, 0, 0, 2, 0, 0) | 要掌握理论并讲清楚 |
| 将一段材料概括成十字以内的标题 | (0, 0, 0, 2, 0, 1, 2) | 忠实概括与字数限制都必须满足 |
| 用指定四字藏头写一首七绝 | (1, 0, 0, 0, 0, 2, 2) | 同时满足原创和诗体约束 |

这 20 条由当前助手试评一次，未作独立人类验证。知识项有 14 条为 2，代码项只有 1 条为 2。先核对知识项是否过宽，再补充代码与非代码边界例子。新增的定向样本与随机盲标样本分开报告。

## 2. 评分可靠性

1. **校准**　两位标注员独立完成 20 题，先不看模型分。每项核对 0 与 2 的冲突及无法判断项，修改锚点并更新版本。修改后重新标记校准题，保留旧版本记录。
2. **盲评**　冻结规则后，在 100 条留出题上用两款不同模型，各独立评三次。每次都使用相同规则和新上下文，记录完整模型版本、解码设置和轮次。由两人独立评分，再讨论分歧。LLM 共 600 份、人工共 200 份整题标注，每份同时覆盖七项。该批用于初步检查，不能据此精确估计低频维度表现。
3. **聚合**　对每项先在模型内求均值，再按模型等权平均。保留每次原始分数。同一模型出现 0 和 2、两模型均值差至少 1 分、缺失或无法判断时标记复核。缺失不填零。人工评级与原始模型分并存，单独记录仲裁结果。阈值为首版建议。
4. **评价**　按维度报告人和人的平均绝对分差、模型均值与人的平均绝对分差、有效样本数。另查各等级频率、0 与 2 冲突及缺失比例。两人都难以一致时先修订评分标准。正式扩标可优先审查分歧并随机抽检一部分一致样本，防止遗漏共同偏差。不可只用分歧样本报告总体误差。

打分时没有必要要求两种模型都给一个请求相同的总分。各维独立保留 0 到 2 的均值。用均值是初始的等距近似，可与中位数或分档比例作敏感性比较。

## 3. 数据与复现

[本地筛选记录](report/snapshot/summary.json) 对应原始数据版本 `6322995ab34d7c2693e3f47dd13fa5caa0789a74`。按 [官方字段说明](https://huggingface.co/datasets/lmarena-ai/arena-human-preference-140k/blob/main/README.md)，同一会话可能含多次评价。第一版限首次投票且完整会话只有一轮，降低把后续互动归因给首条请求的风险。结论只适用于所筛选的单轮明确偏好，不能外推到平局、双方都差或多轮情形。

| 依次筛选 | 对局数 |
|---|---:|
| 全部 | 135,634 |
| 会话首次投票 | 108,315 |
| 再限单轮 | 92,575 |
| 再限有明确赢家 | 67,683 |
| 有效文字请求、两款不同模型 | 67,678 |
| 数据集语言标签为英语或中文 | 39,095 |

中英文子集对应 37,232 条去重请求，保留原始对局票。语言标签可能有误。按首条请求的 NFC 规范化文本、统一换行和首尾去空白后的哈希分组，保留大小写与内部缩进。训练、验证、测试集分别有 29,951、3,610、3,671 条请求。语义近似的改写尚未合并。校准集从训练部分按中英文各抽 10 条，复核集从剩余训练请求中随机抽 100 条，英语标签 93 条、中文标签 7 条。复核集与路由测试集用途独立，中文需另补样才能可靠比较。随机种子为 1729。

在本目录执行。已用 Python 3.12.7 和 pyarrow 16.1.0 检查。本机默认只读已有的七个原始 parquet 分片，可通过 `--source` 指定含 data 子目录的另一个原始数据目录。

```powershell
python -s -B prepare.py
python -s -B scores.py --batch local/calibration.jsonl --out local/judge_inputs
python -s -B scores.py --batch local/calibration.jsonl --ratings local/preview.jsonl --judges codex_preview --repeats 1 --out local/preview_summary
python -s -B test_pilot.py -v
```

`prepare.py` 单独写出训练用的 `local/private/votes.jsonl`，该文件禁止作为标注输入。`scores.py` 生成统一指令和每条请求的本地输入，不调用外部模型。每次只传入 system 和当前行的 user 字段。发送到外部服务之前需完成隐私检查并明确授权范围。由运行程序补入 id、version、source、rater、repeat，模型只返回 scores、note。人工页支持按代号暂存和导出，换浏览器之前须先导出。

正式标注文件按以下命令汇总。J1 和 J2 替换为记录中的模型版本代号。每个评审独立保存一个 JSONL 文件，每行结构参考试标记录。复核集上的一致性分析始终使用最初的独立评分。

```powershell
python -s -B scores.py --batch local/audit.jsonl --ratings J1.jsonl J2.jsonl H1.jsonl H2.jsonl --judges J1 J2 --repeats 3 --out local/audit_summary
```

## 4. 如何验证对路由有用

令 $z(x)$ 为七项需求评分，$e(x)$ 为通用语义向量。按 [Overleaf 会议笔记](https://www.overleaf.com/project/6ae53d7a1d8d805bbb117508) 的 A，先令 $\pi(x)=\operatorname{softmax}(b+Wz(x))$，再以 Arena 对局票拟合

$$
p_{ab}(x)=\sum_{k=1}^{K}\pi_k(x)\,\sigma(r_{a,k}-r_{b,k}).
$$

七项评分是可读的输入，$K$ 是偏好机制数。两者无须相等。不能仅凭输入有“推理”一列，就给一个潜在成分命名为“推理能力”。

扩标后，在同一批投票和划分上比较固定 BT、仅用语义向量、仅用七项评分、两者结合。三个带输入的模型保持相同的拟合流程和调参预算。主要比较“语义加评分”与“仅语义”的留出对数损失，按请求分组计算配对区间，辅报准确率。补充打乱评分的对照。所有输入须能在生成前得到。

中英文对局的 39,095 行均带有完整的 Arena 七项布尔标签。它们可以作为低成本比较对象，但标注定义和本方案不同。应先核对该版本的生成过程是否仅使用首条请求，再用于严格的路由对照。最终如需实时服务，可在训练部分用人工校准过的标签训练小型编码器，独立检查它替代多次 judge 打分后损失多少预测能力。当前没有训练路由模型，两两投票的拟合效果也不能单独证明多候选路由收益。
