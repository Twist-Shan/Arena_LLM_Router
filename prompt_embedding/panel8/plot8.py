"""Plot saved agreement8.py and evaluate.py summaries without loading any prompts."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "local" / "panel8"
AXES = dict(zip("KRMIFEGCVQ", (
    "题面外知识", "分析与推理", "数学与形式推导", "编程与实现", "给定材料处理",
    "讲解与受众适配", "创意与文风", "额外输出约束", "资料检索与核实", "意图理解与澄清")))

INK, DIM, GRID = "#142e44", "#486176", "#d7e2e6"
SINGLE, MEAN, LOSS = "#ae501c", "#007464", "#265fa3"
HIGHLIGHT = "#edf3f6"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def data(directory):
    a = read(directory / "agreement.json")
    loss = read(directory / "evaluation" / "loss.json")
    scores = a["new"]
    names = scores["models"]
    keys = [f"m{i+1}" for i in range(len(names))]
    if (scores["input_sha256"] != loss["panel_sha256"] or
            not scores["rounds"] == loss["rounds"] == 5 or
            a["prompts"] != loss["n_prompts"] or
            loss["models"] != dict(zip(keys, names))):
        raise ValueError("Agreement and loss must use the same five-round panel")
    single, avg = scores["between_single"], scores["between_mean5"]
    kappa = [("十维平均", single["overall"]["qwk"], avg["overall"]["qwk"])]
    for axis, label in AXES.items():
        kappa.append((label, single["by_axis"][axis]["qwk"], avg["by_axis"][axis]["qwk"]))

    def delta(label, left, right):
        change = loss["deltas"][left + " minus " + right]
        expected = loss["loss"][left] - loss["loss"][right]
        if not np.isfinite(expected) or not np.isclose(change["delta"], expected, rtol=0, atol=1e-12):
            raise ValueError(f"Loss contrast mismatch for {label}")
        ci = change.get("ci")
        if ci is not None and (len(ci) != 2 or not np.isfinite(ci).all() or ci[0] > ci[1]):
            raise ValueError(f"Invalid interval for {label}")
        return label, 1000 * change["delta"], None if ci is None else np.array(ci) * 1000

    short = {m["id"]: m["short"] for m in read(ROOT / "panel8" / "plan.json")["models"]}
    effects = [delta("跨模型均分", "all_mean", "across_avg"),
               delta("单模型平均", "within_avg", "single_avg")]
    for key, name in zip(keys, names):
        label = short.get(name, name)
        effects.append(delta("DeepSeek" if label == "DS" else label,
                             key + "_mean", key + "_single_avg"))
    return a, loss, kappa, effects


def number(x, signed=False):
    if x is None:
        return "—"
    if abs(x) < .0005:
        return "0.000"
    return (f"{x:+.3f}" if signed else f"{x:.3f}").replace("-", "−")


def plot(directory=DEFAULT):
    directory = Path(directory)
    agreement, loss, kappa, effects = data(directory)
    n = len(loss["models"])
    available = set(font_manager.get_font_names())
    family = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans SC",
                               "PingFang SC", "Source Han Sans SC") if f in available), None)
    if not family:
        raise RuntimeError("A Chinese font such as Microsoft YaHei or Noto Sans CJK SC is required")
    fig = plt.figure(figsize=(15, 8.45), facecolor="white")

    def text(x, y, s, size=10, color=INK, bold=False, align="left"):
        fig.text(x, y, s, family=family, fontsize=size, color=color, ha=align,
                 va="center", weight="bold" if bold else "normal")

    def rule(y):
        fig.add_artist(plt.Line2D((.035, .965), (y, y), transform=fig.transFigure, lw=1, color=GRID))

    bottom, height = .212, .433

    def chart(start, end, count, summary, xmin, xmax):
        ax = fig.add_axes([start, bottom, end - start, height])
        ax.set(xlim=(xmin, xmax), ylim=(count-.5, -.5), yticks=[])
        ax.xaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 2.5, 5, 10]))
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors=DIM, labelsize=9)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, lw=.7)
        ax.axhspan(-.5, summary-.5, color=HIGHLIGHT, lw=0, zorder=0)
        return ax

    text(.035, .934, "五次评分取均值后，评审一致性与偏好预测的变化", 20.5, bold=True)
    text(.036, .880, f"Arena   /   {agreement['prompts']} 道训练首问   ·   {n} 个模型各 5 轮，Luna 有 4 次未返回"
         f"   ·   {loss['dev_prompts']:,} 道开发首问，共 {loss['dev_votes']:,} 张人类投票", 11, DIM)
    rule(.838)
    text(.035, .788, "跨模型评分一致性", 15, bold=True)
    contrast = agreement["contrasts"]["new.between_mean5 minus new.between_single"]["overall"]
    interval = contrast["ci95"]["qwk"]
    subtitle = f"平均 κ 变化 {number(contrast['qwk'], True)}"
    if interval is not None:
        subtitle += f"，按训练首问配对重抽样的 95% 区间为 [{number(interval[0])}, {number(interval[1])}]"
    text(.035, .742, subtitle + "。", 10, DIM)
    text(.505, .788, "开发集 Log-loss 差值（× 1,000）", 15, bold=True)
    text(.505, .742, "五轮均值训练的损失减去各轮独立训练的平均损失。负值表示改善。", 10, DIM)

    text(.035, .678, "能力维度", 9.6, DIM, True)
    text(.235, .678, "二次加权 κ 越高越一致   →", 9.2, DIM, False, "center")
    text(.364, .678, "单次", 9.6, SINGLE, True, "center")
    text(.437, .678, "五次均值", 9.6, MEAN, True, "center")
    lower = min((x for _, a, b in kappa for x in (a, b) if x is not None), default=0)
    left = chart(.150, .320, len(kappa), 1, np.floor((lower - .025)*10)/10, 1.02)
    left.scatter([.347], [.678], s=35, facecolors="white", edgecolors=SINGLE, lw=1.7,
                 transform=fig.transFigure, clip_on=False)
    left.scatter([.411], [.678], s=33, marker="D", c=MEAN, transform=fig.transFigure, clip_on=False)
    for i, (label, a, b) in enumerate(kappa):
        y = bottom + height*(1-(i+.5)/len(kappa))
        text(.035, y, label, 10.1, INK, not i)
        if a is not None and b is not None:
            left.plot([a, b], [i, i], color="#96aeb9", lw=2.2)
        if a is not None:
            left.scatter(a, i, s=36, facecolors="white", edgecolors=SINGLE, lw=1.7, zorder=3)
        if b is not None:
            left.scatter(b, i, s=40, c=MEAN, marker="D", edgecolors="white", lw=.6, zorder=4)
        text(.364, y, number(a), 10, SINGLE, not i, "center")
        text(.437, y, number(b), 10, MEAN, not i, "center")

    text(.505, .678, "评审", 9.6, DIM, True)
    text(.697, .678, "损失下降     ←     0     →     损失上升", 9.1, DIM, False, "center")
    text(.814, .678, "差值", 9.6, DIM, True, "center")
    text(.916, .678, "95% 区间", 9.6, DIM, True, "center")
    limits = [v for _, point, ci in effects for v in ([point] if ci is None else [point, *ci])]
    edge = max(.01, 1.09*max(abs(x) for x in limits))
    right = chart(.605, .785, len(effects), 2, -edge, edge)
    right.axvline(0, color=DIM, lw=1, ls=(0, (4, 3)))
    for i, (label, value, ci) in enumerate(effects):
        y = bottom + height*(1-(i+.5)/len(effects))
        color = INK if i < 2 else LOSS
        text(.505, y, label, 10.1, INK, i < 2)
        if ci is not None:
            right.hlines(i, *ci, color=color, lw=1.6)
            right.vlines(ci, i-.095, i+.095, color=color, lw=1)
        right.scatter(value, i, c=color, s=44, marker="D" if i < 2 else "o", zorder=3,
                      edgecolors="white", linewidth=.7)
        text(.814, y, number(value, True), 9.8, color, i < 2, "center")
        interval = "—" if ci is None else f"[{number(ci[0])}, {number(ci[1])}]"
        text(.916, y, interval, 9.2, INK, False, "center")
    rule(.143)
    text(.035, .099, f"单次 κ 综合 {n*(n-1)//2} 对评审的全部 {n*(n-1)//2*25} 种轮次组合。跨模型均分先把各评审的分数等权平均，再训练。单模型平均先用各评审的分数分别训练，再对损失差取平均。", 9.7, DIM)
    text(.035, .055, f"右图按开发首问配对重抽样 {loss['bootstrap_draws']:,} 次，固定已拟合的模型。区间包含零时，数据尚不能确定改善方向。", 9.7, DIM)
    path = directory / "comparison.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DEFAULT)
    print(plot(parser.parse_args().directory))
