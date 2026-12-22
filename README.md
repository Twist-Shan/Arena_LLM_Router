# Arena LLM Router

**读到用户的第一条问题后，路由器能比始终选择同一款模型多赢多少？** 这个项目用 Arena 的人类两两偏好票研究三个问题。题面信息能否改善胜负预测？预算相同时，哪些问题值得分配给更贵的模型？取消预算限制后，按题选出的模型能否超过全局第一名？

[下载单文件 HTML 报告](https://github.com/Twist-Shan/Arena_LLM_Router/raw/refs/heads/main/Arena-Router-Report.html) · [报告源码与编辑指南](prompt_embedding/report/README.md) · [实验索引](prompt_embedding/README.md) · [汇总表和图片](prompt_embedding/report/snapshot/)

下载 `Arena-Router-Report.html` 后用浏览器打开。正文、公式、字体、图片和交互表格均已内嵌，可以离线阅读。GitHub 文件页显示源码，下载到本地即可看到完整排版。

## 主要结果

一张有效票记录同一道题上用户更喜欢的回答。预测实验估计这张票的胜方概率，以开发集上的平均对数损失（Log-loss，越小越好）评价。路由实验估计所选模型面对候选池内其余模型时的平均胜率，以两种策略的胜率差衡量收益。两种实验回答的问题不同。

| 问题 | 对照与结果 | 如何理解 |
| --- | --- | --- |
| 读题能否改善胜负预测？ | 在 3,808 张开发票上，只看全局实力的 Log-loss 为 0.645025，加入语义、标签、结构和实力差调整后为 0.636174，再加入十维需求估分后为 0.634876。 | 题面信息改善了预测。最后加入十维估分的损失差为 −0.001298，配对 95% 区间为 [−0.002614, 0.000035]。 |
| 相同预算下，按题分配是否有收益？ | 在 25 款模型中，每千次请求预算为 5 美元时，自由选模相对随机混合的双重稳健估计（DR）为 −1.47 个百分点，95% 区间为 [−5.17, 2.22]。 | 区间跨过零，这一预算下还无法确认增益。报告另行比较了固定各模型调用比例、只调整题目分配的策略。 |
| 没有预算限制时，按题选模能否超过全局第一？ | 允许选择全部 29 款模型时，全量题面策略的 DR 增益为 −2.61 个百分点，95% 区间为 [−4.27, −0.96]。十维策略为 −0.003 个百分点，区间为 [−0.37, 0.35]。 | 全量题面策略在这组比较中表现更差。十维策略只在 0.96% 的题上改变首选，表现接近全局第一。 |

路由结果来自按首问分组的五折交叉拟合。每折用其他四折学习策略，在留出折用逆概率加权（IPS）和 DR 估计收益。无预算实验固定 11,911 道题、12,175 张票与 29 款模型组成的评价池。Top-K 只限制可选模型，所选模型始终面对其余 28 款等权对手。区间为各个比较的点态 95% 区间。估计依赖历史配对概率与样本覆盖，报告中给出了相应假设、敏感性分析和多重比较结果。

[预算实验](prompt_embedding/ope/README.md) · [无预算实验](prompt_embedding/ope/unconstrained.md) · [Top-K 完整结果](prompt_embedding/report/snapshot/best_selection/topk.csv) · [300 对模型的互补性](prompt_embedding/report/snapshot/complementarity/pairs.csv)

## 从源码重建 HTML

需要 Python 3.10 或更高版本，并让 `node` 命令在终端可用。验证环境为 Python 3.12.7 和 Node.js 24.19.0。构建只用 Python 标准库、本地 Node.js 和仓库随附的 KaTeX，无需安装 Python 包、下载模型、配置密钥或调用外部服务。

```bash
git clone https://github.com/Twist-Shan/Arena_LLM_Router.git
cd Arena_LLM_Router
python -B -X utf8 prompt_embedding/report/build.py --check
python -B -X utf8 prompt_embedding/report/build.py
```

`--check` 会在内存中重建并与仓库中的 HTML 比较，不写文件。最后一条命令将更新根目录的 `Arena-Router-Report.html`。只想阅读时，直接下载首页的 HTML 即可。

## 按研究问题找代码

| 报告内容 | 入口 |
| --- | --- |
| 数据筛选、首问分组、胜负标签和 Bradley–Terry 基线 | [prepare.py](prompt_embedding/prepare.py) · [Arena 标签实验](prompt_embedding/arena_comparison.md) |
| 十维需求如何确定、标注和评估 | [开放归纳](prompt_embedding/dimension_selection/) · [评分标准](prompt_embedding/ten_dimensions/rubric.tsv) · [八模型复评](prompt_embedding/panel8/) · [扩大样本](prompt_embedding/panel_all/) |
| 题面特征与偏好预测 | [MiniLM 编码](prompt_embedding/embedding_pilot/) · [小样本预测](prompt_embedding/logloss_pilot/) · [三种表示](prompt_embedding/representations/) |
| 同预算下的策略价值 | [价格假设](prompt_embedding/cost_frontier/) · [五折评估](prompt_embedding/ope/) · [固定调用比例](prompt_embedding/assignment/) · [训练目标](prompt_embedding/objectives/) |
| 无预算下的全局与个性化选模 | [unconstrained.py](prompt_embedding/ope/unconstrained.py) · [topk.py](prompt_embedding/ope/topk.py) · [结果与置信区间](prompt_embedding/report/snapshot/best_selection/) |
| 统计功效、配对设计与模型互补性 | [检出率](prompt_embedding/power/) · [四种配对](prompt_embedding/pairing/) · [自适应抽样](prompt_embedding/adaptive/) · [模型组合](prompt_embedding/complementarity/) |
| 页面正文、公式、图表和交互 | [报告维护指南](prompt_embedding/report/README.md) · [正文](prompt_embedding/report/main_text.txt) · [指标定义](prompt_embedding/report/metrics.txt) |

## 从原始数据复算实验

上面的构建命令会读取仓库中的汇总表、图、正文和实验记录。重跑统计实验还需要原始数据、对应的中间结果和评分。仓库不包含逐条首问、逐票记录、评审调用日志、密钥或模型权重。

1. 按数据提供方的条款取得 [Arena Human Preference 140K 的实验版本](https://huggingface.co/datasets/lmarena-ai/arena-human-preference-140k/tree/6322995ab34d7c2693e3f47dd13fa5caa0789a74)，保留 `data/train-*.parquet` 下的七个分片。默认目录为 `prompt_embedding/local/raw/arena-human-preference-140k/`，也可用环境变量 `ARENA_DATA_DIR` 指向包含 `data/` 的目录。
2. 在独立的 Python 3.12 环境中，从仓库根目录运行下列命令，生成分组和样本汇总。`requirements-research.txt` 只用于研究脚本。

```bash
python -m pip install -r requirements-research.txt
cd prompt_embedding
python -B -X utf8 prepare.py
```

3. 在 `prompt_embedding/` 下，按相应实验目录的 README 运行后续脚本。可用 [summary.json](prompt_embedding/report/snapshot/summary.json) 核对首问数和票数。训练、开发、测试三组分别有 29,951、3,610、3,671 道不同首问。
4. 语义编码还需要 PyTorch、Transformers 和 [指定版本的 MiniLM](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/tree/e8f8c211226b894fcb81acc59f3b34ba3efd5f42)。用 `MINILM_MODEL_DIR` 指定本地权重目录。部分原始绘图脚本使用 Windows 微软雅黑字体，其他系统需替换字体路径。

**复算边界。** 部分试验依赖人工复核、单题评分或重新请求第三方模型。运行相应采集脚本前，请核对可发送的数据、模型版本和计费方式。多次采样的分数可能变化。仅凭仓库快照可重建报告，但无法恢复逐票结果。`local/` 默认由 Git 忽略。更新研究结果时，需要同步审核公开的汇总表、图和正文数值，详见[报告维护指南](prompt_embedding/report/README.md)。

第三方组件和数据来源见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
