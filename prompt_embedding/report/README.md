# Maintaining the offline HTML report

[Project overview](../../README.md) · [Download the report](https://github.com/Twist-Shan/Arena_LLM_Router/raw/refs/heads/main/Arena-Router-Report.html) · [Published inputs](snapshot/)

Run the commands below from the **repository root**. Edit the sources in this directory, then regenerate `Arena-Router-Report.html`. The next build overwrites edits made directly to the generated page.

## Build and verify

Use Python 3.10 or later and a local Node.js installation with `node` on your system path. The build reads the report text, tables from experiment notes, and the files in [`snapshot/`](snapshot/). It uses the bundled [KaTeX archive](katex-0.16.22.zip) to render formulas and embed fonts. No network requests, API keys, raw votes, or extra Python packages are needed.

```bash
python -B -X utf8 prompt_embedding/report/build.py --check
```

This command builds the page in memory and compares it with the saved HTML. Run it on a clean checkout to check the published report, or after rebuilding to confirm that the saved output is current. To write a new HTML file, omit `--check`.

```bash
python -B -X utf8 prompt_embedding/report/build.py
```

The builder checks the split counts, the budget tables, all 300 pairs in the 25-model pool, and their 9,362 votes in aggregate. These checks establish consistency between the page and its inputs. Validating individual vote contributions requires the private experiment outputs described in the [research instructions](../../README.md#run-the-experiments).

## Where to make a change

| Change | Files | What to check |
| --- | --- | --- |
| Main argument, equations, and inline tables | [main_text.txt](main_text.txt) | Preserve section identifiers and line prefixes. Use an adjacent section as a formatting example. |
| Experimental settings and metric definitions | [experiments.txt](experiments.txt) and [metrics.txt](metrics.txt) | Match the identifiers used in the text, navigation, and source references. |
| Tables, figures, and interactive results | [build.py](build.py) and [snapshot/](snapshot/) | Some tables are extracted by position from experiment Markdown files. Check the corresponding report sections after reordering tables. |
| Page structure, captions, and numbering | [scroll.py](scroll.py), [reading.py](reading.py), [narrative.py](narrative.py) | Keep cross-references, table captions, and figure numbers aligned. |
| Layout, contents menu, expandable sections, and print styles | [scroll.css](scroll.css), [reading.css](reading.css), [reading.js](reading.js), [report.js](report.js) | When changing element IDs, update in-page links and browser tests together. |
| Equation rendering | [math_typeset.py](math_typeset.py) and [math_layout.css](math_layout.css) | Check wide equations on narrow screens. The generated page embeds the rendered HTML, accessible MathML, and fonts. |

## Update an experiment

1. Recompute and validate the results under `prompt_embedding/local/`. This directory is ignored by Git. Copy only reviewed aggregate tables and figures into `prompt_embedding/report/snapshot/`, preserving the relative paths expected by the builder.
2. Update the corresponding text in `main_text.txt`, `experiments.txt`, the experiment notes, and any values written directly in `build.py`. A CSV update alone will leave manually written values and interpretations unchanged.
3. Rebuild the HTML. Compare the new figures, axes, captions, sample sizes, baselines, and confidence intervals with the underlying tables. Run `--check` and the browser checks below.
4. Inspect the staged files before publishing. Keep raw prompts, vote-level data, judge responses, credentials, and model caches out of the repository.

## Optional browser checks

Install Playwright and Chromium once in an environment with npm and network access. The test itself opens the local file in an offline browser context.

```bash
npm install --no-save --package-lock=false playwright
npx playwright install chromium
node prompt_embedding/report/verify.cjs
```

[verify.cjs](verify.cjs) checks desktop and mobile layouts, navigation, equations, figures, tables, and interactive controls. It writes screenshots to `prompt_embedding/local/report/`. To use an existing Chromium installation, set `HEADLESS_BROWSER` to the browser executable and skip the Chromium download.

### Archived slide layout

The [slide renderer](story.py) uses a separate layout and an earlier version of the research narrative. The scrolling HTML is the current report. To build and check the archived version, run the following commands.

```bash
python -B -X utf8 prompt_embedding/report/build.py --slides
node prompt_embedding/report/check.cjs
```

The slide file is written to `prompt_embedding/local/report/slides.html`. It leaves the main report unchanged.
