# Arena LLM Router

**Can a router win more human preferences by choosing a different language model for each prompt?**

On the Arena comparisons studied here, prompt features improved predictions of which answer a user would prefer. The routers we evaluated did not consistently improve model selection. With no budget limit, the router using all 416 features scored **2.61 percentage points below** the strongest global model. At a fixed budget, we found no consistent advantage over a randomized mix of models.

[Download the offline report](https://github.com/Twist-Shan/Arena_LLM_Router/raw/refs/heads/main/Arena-Router-Report.html) · [Browse the results](prompt_embedding/report/snapshot/) · [Rebuild the HTML](#rebuild-the-html) · [Run the experiments](#run-the-experiments)

The [HTML report](Arena-Router-Report.html) and most experiment notes are in Chinese. Save `Arena-Router-Report.html` and open it in a browser. The file includes the figures, equations, fonts, and interactive tables. Reading it requires no installation or network connection.

[Data](#data-and-evaluation) · [Preference prediction](#1-does-reading-the-prompt-improve-preference-prediction) · [Routing evaluation](#2-how-do-we-measure-routing-gains) · [With a budget](#with-a-budget) · [Without a budget](#without-a-budget)

## What counts as a win?

An Arena user sees two answers to the same prompt and votes for the one they prefer. We retain votes with a clear winner. If the user prefers model A's answer to model B's, A wins that comparison. A win measures human preference under these conditions. It does not establish that the answer is factually correct.

We use the votes to evaluate two decisions.

| Task | What the model must do | Metric |
| --- | --- | --- |
| Preference prediction | Given a prompt and two model identities, predict the probability that A wins. | Mean log-loss per vote. Lower is better. |
| Routing | Given the prompt, choose a model before either answer is generated. | Estimated win rate against a uniformly sampled alternative. Higher is better. |

For example, suppose A wins a vote. Raising the predicted probability of that outcome from 60% to 80% reduces the loss on that vote. A router that always chooses the more likely winner would have selected A either way.

## Data and evaluation

[`prepare.py`](prompt_embedding/prepare.py) filters [Arena Human Preference 140K](https://huggingface.co/datasets/lmarena-ai/arena-human-preference-140k/tree/6322995ab34d7c2693e3f47dd13fa5caa0789a74) to first votes in single-turn, text-only conversations in English or Chinese. Each comparison must involve two distinct models and have a decisive outcome. We normalize the first user message and assign identical prompts to the same split using a deterministic hash with seed `1729`.

| Split | Distinct prompts | Votes | Use in this study |
| --- | ---: | ---: | --- |
| Training | 29,951 | 31,456 | Fit preference models and run five-fold routing evaluations |
| Development | 3,610 | 3,808 | Compare feature sets and annotation strategies |
| Test | 3,671 | 3,831 | Reserved for future evaluation |

The routing experiments use subsets of the training split with enough model overlap to compare policies. Each prompt appears in one held-out fold. We fit the preference models and estimate model-pair probabilities on the other four folds. The results below are exploratory cross-fitted estimates. The reserved test split remains unused.

## 1. Does reading the prompt improve preference prediction?

A Bradley–Terry model assigns a score $s_i(x)$ to model $i$ on prompt $x$. The probability that A beats B is

$$
p(x,A,B)=\frac{1}{1+\exp\bigl(-(s_A(x)-s_B(x))\bigr)}.
$$

The global model learns one constant score per model. A conditional model lets each score vary with the prompt. For each development vote $t$, let $p_t$ be the predicted probability that A wins and let $y_t$ equal 1 if A wins and 0 if B wins. We report the average negative log probability of the observed choices, using natural logarithms.

$$
\operatorname{LogLoss}=-\frac{1}{N}\sum_{t=1}^{N}
\left[y_t\log p_t+(1-y_t)\log(1-p_t)\right].
$$

| Predictor | Information available | Log-loss on 3,808 development votes |
| --- | --- | ---: |
| Global strength | Model identities only | 0.645025 |
| Base prompt model | 384 MiniLM features, 10 Arena fields, 12 structural features, and a prompt-dependent adjustment to global score differences | 0.636174 |
| Full prompt model | The same 406 features and adjustment, plus 10 predicted capability requirements | **0.634876** |

The last ten features reduced log-loss by about **0.00130**. The paired 95% confidence interval for the change was **[−0.002614, +0.000035]**. It includes zero, so the additional benefit of these ten features remains uncertain.

### What do the ten scores represent?

Each score measures how much the prompt requires a particular capability. For example, a request to translate a paragraph may require close attention to the supplied text and little outside knowledge. A request to verify a claim may require both outside knowledge and source verification.

The [scoring rubric](prompt_embedding/ten_dimensions/rubric.tsv) covers outside knowledge, reasoning, mathematics, programming, processing supplied material, explaining to an audience, creative writing and style, output constraints, retrieval and verification, and intent clarification.

1. **Collect labels.** In the full annotation run, DeepSeek V4.1 Flash 1017, Qwen4 35B A3B, and GLM 5.3 Flash each scored the training prompts once. Judges saw a redacted prompt and the rubric, with no access to answers or human votes. They scored each dimension from 0 to 4 or abstained.
2. **Combine ratings.** For each prompt and dimension, we average the available scores and divide by four to obtain the normalized raw mean. If all three judges abstain, that coordinate supplies no training target. We also evaluated an aggregation based on percentile ranks.
3. **Predict scores for new prompts.** Kernel ridge regression maps a MiniLM text embedding to the ten scores. Training predictions exclude the prompt's own label. Development predictions use training labels only. The router can therefore estimate the ten features without querying the three judges for every new request.

[Annotation study](prompt_embedding/panel_all/README.md) · [Learning curve and loss differences](prompt_embedding/report/snapshot/panel_all/curve.csv) · [Judge agreement](prompt_embedding/panel8/README.md)

## 2. How do we measure routing gains?

For a pool of $M$ models, the value of choosing model $i$ on prompt $x$ is its mean probability of beating the other $M-1$ models. A policy $\pi(i\mid x)$ specifies how often to choose each model. Its value averages over both model choices and prompts.

$$
V(\pi)=\mathbb{E}_{x}\left[
\sum_{i=1}^{M}\pi(i\mid x)
\frac{1}{M-1}\sum_{j\ne i}\Pr(i\text{ beats }j\mid x)
\right].
$$

We report $100[V(\pi)-V(\pi_0)]$ in **percentage points (pp)**, where $\pi_0$ is the baseline for that experiment. A positive gain favors the router. We average repeated votes within a prompt before giving each distinct prompt equal weight.

Arena records only the pair that appeared. For example, the full model switched away from the global best on 1,363 prompts in the unconstrained experiment. Only four recorded votes directly compared its new choice with the global best on those prompts. We estimate policy value from held-out votes in two ways.

- **Inverse propensity scoring (IPS)** weights observed outcomes by how often the policy would use the two models and how unlikely the observed pair was under the estimated pairing process.
- **Doubly robust estimation (DR)** starts with a separately fitted model of win probabilities and uses weighted errors on held-out votes to correct its predictions.

The logs omit the true pairing probabilities. We [estimate them](prompt_embedding/ope/nuisance.py) using information including week, language, and prompt tags. We assume that every relevant pair has a positive chance of appearing and that, conditional on the observed variables, the assignment of model pairs is independent of users' potential preferences. Unobserved selection effects can bias the estimates. The intervals below are paired, pointwise 95% confidence intervals (CIs) conditional on the fitted models. They exclude variation from retraining.

### With a budget

We include **25 models** with historical prices and at least 40 appearances in each of eight full weeks. The evaluation window runs from May 29 to July 24, 2025. The sample contains **9,200 prompts and 9,362 votes**. We use [historical token prices](prompt_embedding/cost_frontier/prices.csv) and average token counts from each training fold to estimate cost. The budget limits average spending across a batch of requests.

The randomized baseline chooses models in proportions learned on the training folds, using the same probabilities for every prompt. At **USD 5 per 1,000 requests**, its estimated DR win rate was **65.61%**. We tested two ways to use prompt information. The first adds a calibration step to the full model that rescales score differences. The second uses the ten predicted requirements to decide which requests each model handles.

| Policy compared with the randomized baseline | DR win rate | DR gain, pp [95% CI] | IPS gain, pp [95% CI] |
| --- | ---: | ---: | ---: |
| Let the calibrated full model choose both usage shares and assignments | 64.14% | −1.47 [−5.17, +2.22] | −1.59 [−7.58, +4.39] |
| Keep the baseline's usage shares and assign prompts using the ten scores | 66.93% | +1.32 [−0.62, +3.18] | +3.68 [−0.25, +6.88] |

The second comparison holds each model's share of calls fixed. It asks whether the router can match those calls to more suitable prompts. Both intervals for that policy include zero. Across all 214 budget levels, the simultaneous confidence bands for the first policy's gain also include zero throughout. The rows differ in both the predictor and the allocation rule. To isolate the effect of changing the prompt representation, see the [fixed-share comparison](prompt_embedding/representations/README.md).

[Budget comparisons](prompt_embedding/report/snapshot/ope/contrasts.csv) · [Fixed-share results](prompt_embedding/report/snapshot/assignment/gains.csv) · [Methods and simultaneous intervals across budgets](prompt_embedding/ope/README.md)

### Without a budget

Keeping the same date and activity filters while dropping the price requirement expands the pool to **29 models, 11,911 prompts, and 12,175 votes**. The baseline chooses the model with the highest global Bradley–Terry score in each training fold. All five folds selected **Gemini 2.5 Pro**. Its estimated DR win rate was **71.249%**.

Both routers choose the model with the highest predicted mean win probability against the other 28 candidates. The full model uses the 416 features described above. The extra score calibration used in the budget experiment is disabled here. The ten-score model uses a separate intercept for each candidate and only the ten predicted requirements to adjust it.

| Policy compared with the global best | Prompts where the choice changed | DR gain, pp [95% CI] | IPS gain, pp [95% CI] |
| --- | ---: | ---: | ---: |
| Full prompt model | 1,363 (11.44%) | −2.61 [−4.27, −0.96] | −4.47 [−6.97, −1.95] |
| Ten-score model | 114 (0.96%) | −0.003 [−0.37, +0.35] | −0.21 [−0.73, +0.26] |

The full model underperformed the global best in this pool. The ten-score model made the same choice as the global best on 99.04% of prompts. Its near-zero average gain tells us little about the small subset of prompts on which it switched.

We also limited the router to the top **2, 3, 5, 10, or 29** models in each fold's global ranking. Every selected model still faced the other 28 models in the evaluation. Even with only two eligible choices, the full model's estimated DR gain was −1.89 points [−3.24, −0.67].

[Unconstrained evaluation](prompt_embedding/ope/unconstrained.md) · [Top-K results](prompt_embedding/report/snapshot/best_selection/topk.csv) · [Fold rankings](prompt_embedding/report/snapshot/best_selection/rankings.json)

## Rebuild the HTML

Use Python 3.10 or later and make sure `node` is on your system path. We verified the build with Python 3.12.7 and Node.js 24.19.0. The renderer uses the Python standard library and the bundled KaTeX archive. It runs offline without model weights, API keys, or additional packages.

```bash
git clone https://github.com/Twist-Shan/Arena_LLM_Router.git
cd Arena_LLM_Router
python -B -X utf8 prompt_embedding/report/build.py --check
```

The check rebuilds the page in memory and compares it with the committed HTML. To regenerate the file after editing the sources, run the following command from the repository root.

```bash
python -B -X utf8 prompt_embedding/report/build.py
```

Open `Arena-Router-Report.html` in the repository root. The [report maintenance guide](prompt_embedding/report/README.md) covers editing, browser tests, and updating the [public snapshot](prompt_embedding/report/snapshot/). A successful build verifies that the page matches the saved inputs. Recomputing the statistical estimates requires additional data.

## Run the experiments

The repository includes research code, aggregate results, and figures. Raw prompts, individual votes, per-prompt judge ratings, API logs, credentials, and model weights stay outside Git.

### Prepare the data

1. Obtain the [dataset revision used in this study](https://huggingface.co/datasets/lmarena-ai/arena-human-preference-140k/tree/6322995ab34d7c2693e3f47dd13fa5caa0789a74) under the provider's terms. Keep all seven `data/train-*.parquet` shards together.
2. Place the dataset under `prompt_embedding/local/raw/arena-human-preference-140k/`, or set `ARENA_DATA_DIR` to the directory containing `data/`.
3. In the repository root, create an isolated environment with Python 3.12. This keeps the pinned NumPy and PyArrow versions together.

```bash
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on macOS or Linux, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. Then run the following commands. The `-s` flag excludes packages installed in the user site directory.

```bash
python -m pip install -r requirements-research.txt
cd prompt_embedding
python -s -B -X utf8 prepare.py
python -s -B -X utf8 -m unittest test_pilot
python -s -B -X utf8 arena_tags.py
```

`prepare.py` creates local data files and review pages. Compare the prompt and vote counts in `local/summary.json` with [the published split counts](prompt_embedding/report/snapshot/summary.json). The two tests check prompt separation and scoring utilities. `arena_tags.py` builds the Arena features and saves development losses for the tag-based baselines in `local/tag_dev.json`.

### Choose an experiment

Run the scripts from `prompt_embedding/`. The linked directories contain the experiment notes and scripts. Later stages consume outputs from earlier ones.

| Research question | Entry points |
| --- | --- |
| How were the dimensions selected and scored? | [Open coding](prompt_embedding/dimension_selection/) · [Rubric and examples](prompt_embedding/ten_dimensions/) · [Repeated scoring](prompt_embedding/panel8/) |
| How are prompt features learned? | [MiniLM encoder](prompt_embedding/embedding_pilot/) · [Small-sample experiments](prompt_embedding/logloss_pilot/) · [Full annotation run](prompt_embedding/panel_all/) |
| How do costs, training objectives, and representations affect routing? | [Cost assumptions](prompt_embedding/cost_frontier/) · [Five-fold evaluation](prompt_embedding/ope/) · [Fixed shares](prompt_embedding/assignment/) · [Objectives](prompt_embedding/objectives/) · [Representations](prompt_embedding/representations/) |
| What changes when the router can choose any model? | [Global versus personalized selection](prompt_embedding/ope/unconstrained.py) · [Top-K sweep](prompt_embedding/ope/topk.py) |
| How many votes are needed to detect a gain? | [Power simulations](prompt_embedding/power/) · [Pair sampling](prompt_embedding/pairing/) · [Adaptive sampling](prompt_embedding/adaptive/) |
| Which models perform well on different prompts? | [Complementarity analysis](prompt_embedding/complementarity/) · [All 300 model pairs](prompt_embedding/report/snapshot/complementarity/pairs.csv) |

**Additional requirements.** The encoder needs PyTorch, Transformers, and the [pinned MiniLM weights](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/tree/e8f8c211226b894fcb81acc59f3b34ba3efd5f42). Set `MINILM_MODEL_DIR` to the local weights directory. Some plotting scripts refer to Microsoft YaHei on Windows. Adjust the font path if you regenerate those figures on another system.

Some annotation studies require human review or paid requests to third-party models. Check data permissions, model availability, and costs before running collection scripts. New ratings can differ from the original sample. Aggregate tables alone cannot recover the original per-prompt ratings or reproduce every downstream estimate exactly.

[Experiment index](prompt_embedding/README.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)
