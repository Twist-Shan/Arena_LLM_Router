"""Draw completed learning-curve points from evaluation/loss.json.

    python -s -B panel_all/plot.py --directory local/panel_all
"""
import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MaxNLocator, NullLocator
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "local" / "panel_all"
sys.path.insert(0, str(ROOT))
from panel5000.plot import INK, DIM, GRID, RAW, RANK, PAIR, SIZES, chinese_font, number

BASE = 5000
BASE_FILL, NEW_FILL = "#eaf1f9", "#e8f5f1"
METHODS = (("raw", "Raw Mean", RAW), ("rank", "Rank-based", RANK))


def load(directory):
    report = json.loads((directory / "evaluation" / "loss.json").read_text(encoding="utf-8"))
    sizes = sorted(report["sizes"])
    # Accept a changed final count while keeping at most one full-data endpoint.
    planned = set(report.get("planned_sizes", sizes))
    if (not sizes or len(set(sizes)) != len(sizes) or not set(sizes) <= planned or
            sum(n > 20000 for n in sizes) > 1 or
            any(n not in (*SIZES, 10000, 20000) and n <= 20000 for n in sizes)):
        raise ValueError("Expected distinct completed training sizes from the evaluation plan")
    loss = report["loss"]

    def paired(a, b):
        # The two methods share the same votes. Use the actual paired draws.
        change = report["deltas"][f"{a} minus {b}"]
        delta, (lo, hi) = change["delta"], change["ci"]
        if (not np.isfinite([delta, lo, hi]).all() or lo > hi or
                not np.isclose(loss[a]-loss[b], delta, atol=1e-12, rtol=0)):
            raise ValueError(f"Inconsistent contrast for {a} minus {b}")
        return 1000*np.array([delta, lo, hi])

    curves = np.array([[loss[f"{key}_{n}"] for n in sizes] for key, _, _ in METHODS])
    if not np.isfinite(curves).all() or not np.isfinite(loss["shared"]):
        raise ValueError("Expected finite Log-loss values")
    comparison = np.array([paired(f"rank_{n}", f"raw_{n}") for n in sizes])
    extension = {}
    if BASE in sizes:
        for n in sizes:
            if n > BASE:
                extension[n] = [paired(f"{key}_{n}", f"{key}_{BASE}") for key, _, _ in METHODS]
    return report, np.array(sizes), curves, comparison, extension


def plot(directory=DEFAULT):
    directory = Path(directory)
    report, sizes, (raw, rank), comparison, extension = load(directory)
    shared = report["loss"]["shared"]
    font = chinese_font()
    # Keep the same point sizes when rendering partial reports without the last table.
    crop = 0 if extension else .150
    fig = plt.figure(figsize=(16.2, 11*(1-crop)), facecolor="white")

    def ypos(y):
        return (y-crop)/(1-crop)

    def text(x, y, label, size=10, color=INK, bold=False, align="left"):
        fig.text(x, ypos(y), label, fontsize=size, family=font, color=color, ha=align,
                 va="center", weight="bold" if bold else "normal")

    def rule(y):
        fig.add_artist(plt.Line2D([.036, .964], [ypos(y)]*2, transform=fig.transFigure,
                                  lw=.85, color=GRID))

    def shade(left, bottom, width, height, color):
        fig.add_artist(plt.Rectangle((left, ypos(bottom)), width, height/(1-crop),
                                     transform=fig.transFigure, color=color, lw=0, zorder=-1))

    bottom, height = .423, .325

    def chart(start, width):
        ax = fig.add_axes([start, ypos(bottom), width, height/(1-crop)], facecolor="none")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, colors=DIM, labelsize=9.1)
        ax.set_axisbelow(True)
        return ax

    text(.036, .946, "训练首问数量与偏好预测损失", 20, bold=True)
    text(.037, .900, f"Arena   /   三个模型各评一轮   ·   {report['train_votes']:,} 张训练票"
         f"   ·   {report['dev_prompts']:,} 道开发首问，共 {report['dev_votes']:,} 张人类投票", 11, DIM)
    text(.555, .945, "Raw Mean", 10.5, RAW, True)
    text(.630, .945, "取各评审的原始分数均值，再除以 4。", 10.1, DIM)
    text(.555, .902, "Rank-based", 10.5, RANK, True)
    text(.630, .902, "在当前训练集内按评审、按维度换算为百分位，再取均值。", 10.1, DIM)
    rule(.864)
    text(.036, .825, "开发集 Log-loss", 14.6, bold=True)
    text(.199, .825, "越低越好", 10.4, DIM)
    text(.555, .825, "Rank-based 减 Raw Mean（× 1,000）", 14.6, bold=True)
    text(.964, .825, "负值表示 Rank-based 更好", 10, DIM, align="right")

    main = chart(.092, .415)
    main.set_xscale("log")
    pad = (sizes[-1]/sizes[0])**.036 if len(sizes) > 1 else 1.5
    main.set_xlim(sizes[0]/pad, sizes[-1]*pad)
    main.set_xticks(sizes, [f"{n//1000}k" if n % 1000 == 0 else f"{n:,}" for n in sizes])
    main.xaxis.set_minor_locator(NullLocator())
    for label, n in zip(main.get_xticklabels(), sizes):
        if n >= BASE:
            label.set_weight("bold")
            label.set_color(PAIR if n == BASE else RANK)
    if extension:
        main.axvspan(BASE, main.get_xlim()[1], color=NEW_FILL, lw=0, zorder=0)
        main.axvline(BASE, color=PAIR, lw=1, ls=(0, (4, 3)), zorder=1)
    main.set_xlabel("有评分的训练首问数量（对数刻度）", family=font, color=DIM,
                    fontsize=9.8, labelpad=8)
    ymin, ymax = min(*raw, *rank, shared), max(*raw, *rank, shared)
    margin = max(.0001, (ymax-ymin)*.105)
    main.set_ylim(ymin-margin, ymax+margin)
    main.yaxis.set_major_locator(MaxNLocator(6, steps=[1, 2, 5, 10]))
    main.yaxis.set_major_formatter(FormatStrFormatter("%.5f" if ymax-ymin < .001 else "%.4f"))
    main.grid(axis="y", color=GRID, lw=.8)
    main.plot(sizes, raw, label="Raw Mean", color=RAW, lw=2.35, marker="o", mfc="white",
              ms=9, mew=1.85, zorder=3)
    main.plot(sizes, rank, label="Rank-based", color=RANK, lw=2.1, ls=(0, (4, 2)), marker="D",
              ms=5.9, mec="white", mew=.5, zorder=4)
    main.axhline(shared, color=DIM, lw=1.35, ls=(0, (2, 2.5)),
                 label=f"shared（不加评分） {shared:.6f}")
    main.legend(loc="center", bbox_to_anchor=(.49, 1.115), ncol=3, frameon=False,
                prop={"family": font, "size": 9.7}, handlelength=2.3,
                columnspacing=1.65, handletextpad=.63)

    text(.555, .785, "题数", 9.8, DIM, True)
    text(.694, .785, "←  Rank-based 更低        Raw Mean 更低  →", 8.8, DIM, align="center")
    text(.814, .785, "差值", 9.8, DIM, True, "center")
    text(.916, .785, "配对 95% 区间", 9.8, DIM, True, "center")
    paired = chart(.604, .180)
    edge = max(.01, 1.1*np.abs(comparison).max())
    paired.set(xlim=(-edge, edge), ylim=(len(sizes)-.5, -.5), yticks=[])
    paired.xaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 2.5, 5, 10]))
    paired.grid(axis="x", color=GRID, lw=.8)
    paired.axvline(0, color=DIM, lw=1.1, ls=(0, (4, 3)))
    row = height/len(sizes)
    cap = .0038/row
    for i, (n, (delta, lo, hi)) in enumerate(zip(sizes, comparison)):
        y = bottom + height - (i+.5)*row
        highlight = n >= BASE
        if highlight:
            fill = BASE_FILL if n == BASE else NEW_FILL
            h = min(.046, row)
            shade(.550, y-h/2, .417, h, fill)
        text(.555, y, f"{n:,}", 10, INK, highlight)
        paired.hlines(i, lo, hi, color=PAIR, lw=1.75)
        paired.vlines([lo, hi], i-cap, i+cap, color=PAIR, lw=1.1)
        paired.scatter(delta, i, color=PAIR, s=46, edgecolors="white", lw=.7, zorder=3)
        text(.814, y, number(delta, True), 10, PAIR, highlight, "center")
        text(.916, y, f"[{number(lo)}, {number(hi)}]", 9.5, INK, highlight, "center")

    rule(.348)
    text(.036, .318, "训练首问数", 9.7, DIM, True)
    text(.036, .284, "Raw Mean", 10, RAW, True)
    text(.036, .250, "Rank-based", 10, RANK, True)
    width = .823/len(sizes)
    for i, n in enumerate(sizes):
        x = .141 + width*(i+.5)
        if n >= BASE:
            w = min(.118, width)
            shade(x-w/2, .225, w, .123, BASE_FILL if n == BASE else NEW_FILL)
        text(x, .318, f"{n:,}", 9.7, DIM, True, "center")
        text(x, .284, f"{raw[i]:.6f}", 10.3, RAW, n >= BASE, "center")
        text(x, .250, f"{rank[i]:.6f}", 10.3, RANK, n >= BASE, "center")
    rule(.225)

    if extension:
        text(.036, .188, "扩大样本后，损失变化多少？", 13, bold=True)
        text(.036, .150, "各方法分别减去自身在 5,000 题时的损失。", 9.7, DIM)
        text(.036, .114, "差值及配对 95% 区间均乘以 1,000，负值表示改善。", 9.7, DIM)
        for i, (_, label, color) in enumerate(METHODS):
            text(.317, .150-i*.036, label, 10.2, color, True)
        for j, (n, values) in enumerate(extension.items()):
            x = .394 + .57*(j+.5)/len(extension)
            text(x, .189, f"{n:,} 题", 10, INK, True, "center")
            for i, (delta, lo, hi) in enumerate(values):
                label = f"{number(delta, True)}   [{number(lo)}, {number(hi)}]"
                text(x, .150-i*.036, label, 10.2, METHODS[i][2], False, "center")
        rule(.075)
    text(.036, .037+crop, f"各规模使用同一题序的前 N 道训练首问。固定拟合结果，按开发首问配对重抽样"
         f" {report['bootstrap_draws']:,} 次。区间未计入重新抽取训练首问的影响。", 9.7, DIM)
    path = directory / "curve.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DEFAULT)
    print(plot(parser.parse_args().directory))
