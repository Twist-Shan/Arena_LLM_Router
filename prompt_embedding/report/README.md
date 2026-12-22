# HTML 报告维护指南

[返回项目首页](../../README.md) · [下载滚动版 HTML](https://github.com/Twist-Shan/Arena_LLM_Router/raw/refs/heads/main/Arena-Router-Report.html)

本页的命令均从仓库根目录执行。日常维护先编辑源文件，再生成 `Arena-Router-Report.html`。直接修改生成的 HTML 会在下次构建时被覆盖。

## 修改内容时从哪里入手

| 要改的内容 | 源文件 | 注意事项 |
| --- | --- | --- |
| 论证、公式和正文中的表格 | [main_text.txt](main_text.txt) | 保留小节标识和行首标记。相邻段落可作为格式范例。 |
| 实验设置、补充说明和指标定义 | [experiments.txt](experiments.txt) · [metrics.txt](metrics.txt) | 实验标识用于关联正文、导航和资料来源。 |
| 汇总表、内嵌图片、预算及模型对查询 | [build.py](build.py) · [snapshot/](snapshot/) | 构建器还会按顺序提取各实验 Markdown 中的表格。调整表格顺序后检查正文引用。 |
| 页面装配、图注、章节与公式编号 | [scroll.py](scroll.py) · [reading.py](reading.py) · [narrative.py](narrative.py) | Python 读取模板，将各节和图表装配成单文件报告。 |
| 布局、目录、折叠、查询和打印 | [scroll.css](scroll.css) · [reading.css](reading.css) · [reading.js](reading.js) · [report.js](report.js) | 改变元素 ID 时，检查锚点及浏览器测试。 |
| 数学排版 | [math_typeset.py](math_typeset.py) · [math_layout.css](math_layout.css) | Node.js 使用 [KaTeX 包](katex-0.16.22.zip) 预渲染公式，将字体和 MathML 写入 HTML。 |

## 构建与检查

```bash
python -B -X utf8 prompt_embedding/report/build.py
python -B -X utf8 prompt_embedding/report/build.py --check
```

检查模式重新生成页面并与当前 HTML 比较。它也会执行构建器中的数据检查，包括三组样本数、预算表、300 种模型组合及 9,362 张配对票。它验证的是页面与输入文件的一致性。若要验证估计量，还需使用逐票数据和相应的研究脚本。

### 可选的浏览器回归测试

在安装了 npm 的环境中准备 Playwright 和 Chromium。浏览器测试会在离线页面中执行，首次安装依赖需要联网。

```bash
npm install --no-save --package-lock=false playwright
npx playwright install chromium
node prompt_embedding/report/verify.cjs
```

[verify.cjs](verify.cjs) 检查桌面、窄屏、目录、公式、图表和交互控件。截图保存在 `prompt_embedding/local/report/`。已有可用的 Chromium 时，可用环境变量 `HEADLESS_BROWSER` 指定可执行文件。旧版幻灯片布局使用独立的 [story.py](story.py) 和 [check.cjs](check.cjs)，只保留历史演示用途，内容以滚动版为准。

```bash
python -B -X utf8 prompt_embedding/report/build.py --slides
node prompt_embedding/report/check.cjs
```

### 更新实验结果

1. 实验脚本把中间文件写到 `prompt_embedding/local/`。完成逐票核对后，选择公开所需的汇总表和图，按相同相对路径放到 `prompt_embedding/report/snapshot/`。请勿整体复制 `local/`。
2. 检查 `main_text.txt`、`experiments.txt`、各实验的 Markdown 表格和 `build.py` 中引用该结果的文字。页面中部分数字和结论由作者手写，替换 CSV 后仍需同步更新。
3. 重新构建，核对正文、图注和置信区间，再运行 `--check` 和浏览器测试。提交前检查暂存文件，排除首问原文、投票、调用记录、账户信息、密钥和模型缓存。
