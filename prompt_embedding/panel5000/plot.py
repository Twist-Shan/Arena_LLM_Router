"""Draw the learning curves from evaluation/loss.json. No prompts or API access.

    python -s -B panel5000/plot.py --directory local/panel5000
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MaxNLocator, NullLocator
import numpy as np

DEFAULT = Path(__file__).resolve().parents[1] / "local" / "panel5000"
SIZES = (100, 200, 500, 1000, 2000, 3000, 4000, 5000)
INK, DIM, GRID = "#152e44", "#496277", "#d9e3e9"
RAW, RANK, PAIR = "#b14c15", "#007465", "#245f9c"


def load(directory):
    report = json.loads((directory / "evaluation" / "loss.json").read_text(encoding="utf-8"))
    sizes = report["sizes"]
    if not sizes or sorted(sizes) != [n for n in SIZES if n in sizes]:
        raise ValueError(f"Expected distinct completed sizes from {SIZES}")
    # Use the paired intervals stored by evaluate.py, never subtract marginal intervals.
    losses, rows = report["loss"], []
    for n in sorted(sizes):
        a, b = f"raw_{n}", f"rank_{n}"
        change = report["deltas"][f"{b} minus {a}"]
        delta, (lo, hi) = change["delta"], change["ci"]
        if lo > hi or not np.isclose(losses[b]-losses[a], delta, rtol=0, atol=1e-12):
            raise ValueError(f"Inconsistent rank minus raw contrast at n={n}")
        rows.append((n, losses[a], losses[b], delta, lo, hi))
    if not np.isfinite(rows).all() or not np.isfinite(losses["shared"]):
        raise ValueError("Expected finite losses and paired intervals")
    return report, np.asarray(rows).T


def number(x, signed=False):
    if abs(x) < .0005:
        return "0.000"
    return (f"{x:+.3f}" if signed else f"{x:.3f}").replace("-", "−")


def chinese_font():
    available = set(font_manager.get_font_names())
    for family in ("Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans SC",
                   "PingFang SC", "Source Han Sans SC"):
        if family in available:
            return family
    raise RuntimeError("A Chinese font such as Microsoft YaHei or Noto Sans CJK SC is required")


def plot(directory=DEFAULT):
    directory = Path(directory)
    report, values = load(directory)
    n, raw, rank = values[:3]
    diff, lo, hi = values[3:] * 1000
    shared = report["loss"]["shared"]
    labels = [f"{int(v):,}" for v in n]
    family = chinese_font()
    fig = plt.figure(figsize=(15.6, 9), facecolor="white")

    def text(x, y, label, size=10, color=INK, bold=False, align="left"):
        fig.text(x, y, label, fontsize=size, family=family, color=color, ha=align,
                 va="center", weight="bold" if bold else "normal")

    def rule(y):
        fig.add_artist(plt.Line2D([.036, .964], [y, y], transform=fig.transFigure,
                                  lw=.85, color=GRID))

    bottom, height = .328, .370

    def chart(start, width):
        ax = fig.add_axes([start, bottom, width, height])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, colors=DIM, labelsize=9.1)
        ax.set_axisbelow(True)
        return ax

    text(.036, .938, "训练首问数量与偏好预测损失", 20, bold=True)
    text(.037, .884, f"Arena   /   三个模型各评一轮   ·   {report['train_votes']:,} 张训练票"
         f"   ·   {report['dev_prompts']:,} 道开发首问，共 {report['dev_votes']:,} 张人类投票", 11, DIM)
    text(.555, .935, "Raw Mean", 10.5, RAW, True)
    text(.630, .935, "取各评审的原始分数均值，再除以 4。", 10.1, DIM)
    text(.555, .888, "Rank-based", 10.5, RANK, True)
    text(.630, .888, "在当前训练集内按评审、按维度换算为百分位，再取均值。", 10.1, DIM)
    rule(.844)
    text(.036, .796, "开发集 Log-loss", 14.6, bold=True)
    text(.199, .795, "越低越好", 10.4, DIM)
    text(.555, .796, "Rank-based 减 Raw Mean（× 1,000）", 14.6, bold=True)
    text(.964, .795, "负值表示 Rank-based 更好", 10, DIM, align="right")

    main = chart(.092, .408)
    main.set_xscale("log")
    pad = (n[-1]/n[0])**.035 if len(n) > 1 else 1.5
    main.set_xlim(n[0]/pad, n[-1]*pad)
    # The final two sample sizes are close on a log axis. Keep the exact values in the table.
    main.set_xticks(n, [f"{x/1000:g}k" if x >= 1000 else f"{x:g}" for x in n])
    main.xaxis.set_minor_locator(NullLocator())
    main.set_xlabel("有评分的训练首问数量（对数刻度）", family=family, color=DIM,
                    fontsize=9.8, labelpad=8)
    ymin, ymax = min(*raw, *rank, shared), max(*raw, *rank, shared)
    margin = max(.0001, (ymax-ymin)*.105)
    main.set_ylim(ymin-margin, ymax+margin)
    main.yaxis.set_major_locator(MaxNLocator(6, steps=[1, 2, 5, 10]))
    main.yaxis.set_major_formatter(FormatStrFormatter("%.5f" if ymax-ymin < .001 else "%.4f"))
    main.grid(axis="y", color=GRID, lw=.8)
    main.plot(n, raw, label="Raw Mean", color=RAW, lw=2.35, marker="o", mfc="white",
              ms=9, mew=1.85, zorder=3)
    main.plot(n, rank, label="Rank-based", color=RANK, lw=2.1, ls=(0, (4, 2)), marker="D",
              ms=5.9, mec="white", mew=.5, zorder=4)
    main.axhline(shared, color=DIM, lw=1.35, ls=(0, (2, 2.5)),
                 label=f"shared（不加评分） {shared:.6f}")
    main.legend(loc="center", bbox_to_anchor=(.49, 1.119), ncol=3, frameon=False,
                prop={"family": family, "size": 9.7}, handlelength=2.3,
                columnspacing=1.65, handletextpad=.63)

    text(.555, .743, "题数", 9.8, DIM, True)
    text(.694, .743, "←  Rank-based 更低        Raw Mean 更低  →", 8.8, DIM, align="center")
    text(.814, .743, "差值", 9.8, DIM, True, "center")
    text(.916, .743, "配对 95% 区间", 9.8, DIM, True, "center")
    paired = chart(.604, .180)
    edge = max(.01, 1.1*np.abs([diff, lo, hi]).max())
    paired.set(xlim=(-edge, edge), ylim=(len(n)-.5, -.5), yticks=[])
    paired.xaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 2.5, 5, 10]))
    paired.grid(axis="x", color=GRID, lw=.8)
    paired.axvline(0, color=DIM, lw=1.1, ls=(0, (4, 3)))
    cap = .09*len(n)/len(SIZES)
    for i, label in enumerate(labels):
        y = bottom + height*(1-(i+.5)/len(n))
        primary = n[i] == 5000
        text(.555, y, label, 10.1, INK, primary)
        if primary:
            paired.axhspan(i-.5, i+.5, color="#edf3f6", lw=0, zorder=0)
        paired.hlines(i, lo[i], hi[i], color=PAIR, lw=1.8)
        paired.vlines([lo[i], hi[i]], i-cap, i+cap, color=PAIR, lw=1.1)
        paired.scatter(diff[i], i, color=PAIR, s=47, edgecolors="white", lw=.7, zorder=3)
        text(.814, y, number(diff[i], True), 10.1, PAIR, True, "center")
        text(.916, y, f"[{number(lo[i])}, {number(hi[i])}]", 9.6, INK, primary, "center")

    rule(.239)
    text(.036, .208, "训练首问数", 9.7, DIM, True)
    text(.036, .165, "Raw Mean", 10, RAW, True)
    text(.036, .122, "Rank-based", 10, RANK, True)
    for i, x in enumerate(.151 + .816*(np.arange(len(n))+.5)/len(n)):
        text(x, .208, labels[i], 9.7, DIM, True, "center")
        text(x, .165, f"{raw[i]:.6f}", 10.5, RAW, n[i] == 5000, "center")
        text(x, .122, f"{rank[i]:.6f}", 10.5, RANK, n[i] == 5000, "center")
    rule(.087)
    text(.036, .044, f"各规模使用同一题序的前 N 道训练首问。固定拟合结果，按开发首问配对重抽样"
         f" {report['bootstrap_draws']:,} 次。区间未计入重新抽取训练首问的影响。", 9.7, DIM)
    path = directory / "curve.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DEFAULT)
    print(plot(parser.parse_args().directory))
