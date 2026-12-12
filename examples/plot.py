"""Regenerate the README figure. Requires matplotlib and a Chinese font."""
from pathlib import Path
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib import font_manager

D = Path(__file__).resolve().parent
for family in (
    "Microsoft YaHei",
    "Noto Sans CJK SC",
    "PingFang SC",
    "WenQuanYi Micro Hei",
    "SimHei",
):
    if family in {f.name for f in font_manager.fontManager.ttflist}:
        plt.rcParams["font.family"] = family
        break
plt.rcParams.update(
    {
        "axes.unicode_minus": False,
        "font.size": 10.5,
        "text.color": "#19384b",
        "axes.labelcolor": "#244454",
        "xtick.color": "#385660",
        "ytick.color": "#385660",
        "axes.edgecolor": "#BCD0D2",
        "axes.titleweight": "bold",
    }
)
report = json.loads((D / "summary.json").read_text())
fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.25), gridspec_kw=dict(width_ratios=[1.25, 1]))
fig.subplots_adjust(left=0.078, right=0.98, bottom=0.23, top=0.775, wspace=0.22)
blue = "#2756AE"
teal = "#008476"
orange = "#C56126"


def series(ax, key, label, color):
    data = np.genfromtxt(D / (key + ".csv"), delimiter=",", names=True)
    peak = report[key]["peak_hz"]
    sel = data["hz"] == peak
    assert sel.sum() == 1 and abs(report[key]["mean"] - data["mean"][sel][0]) < 1e-10
    ax.scatter(
        data["hz"] / 1e6,
        data["mean"],
        s=8,
        c=color,
        alpha=0.84,
        lw=0,
        label=f"{label}   {peak/1e6:.3f}",
    )
    ax.scatter(
        peak / 1e6, report[key]["mean"], s=75, facecolor="none", edgecolor=color, lw=1.7, zorder=4
    )


for i, ax in enumerate(axes):
    ax.axvline(4698, color="#637783", linestyle=(0, (3, 3)), linewidth=1.05, zorder=1)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e1eaec", linewidth=0.85)
    ax.spines[["top", "right"]].set_visible(False)
    ax.ticklabel_format(axis="x", useOffset=False)
    ax.tick_params(length=3)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.set_xlabel("源端驱动频率（兆赫）", labelpad=7)

first, second = axes
first.set(xlim=(4695, 4705), ylim=(0, 0.58), ylabel="目标端平均非基态概率")
first.set_title("A    五模校准前后", loc="left", pad=11)
series(first, "original_5", "表值作裸频", orange)
series(first, "calibrated_5", "校准后", blue)
first.legend(loc="upper right", frameon=False, fontsize=9.7, markerscale=2)
second.set(xlim=(4696.5, 4699.6), ylim=(0.36, 0.53))
second.set_title("B    共用校准参数，改变传输线模式数", loc="left", pad=11)
series(second, "calibrated_3", "三模", teal)
series(second, "calibrated_5", "五模", blue)
series(second, "calibrated_7", "七模", orange)
second.legend(
    loc="upper center",
    ncol=3,
    columnspacing=0.85,
    handlelength=0.7,
    handletextpad=0.3,
    frameon=True,
    facecolor="white",
    edgecolor="none",
    fontsize=9,
    markerscale=2,
)
fig.text(0.045, 0.925, "Duffing 模型   /   源端激发时的目标响应", weight="bold", fontsize=16)
fig.text(0.046, 0.088, "空心圆为复算后的区间峰，图例数字为峰频（兆赫）。竖虚线为论文目标工作点 4698 兆赫。", fontsize=10.5)
fig.text(
    0.046, 0.037, "驱动强度 45 兆赫，仅源端持续驱动，平均 0 至 6 微秒。点为实际计算值，右图放大了峰区。", fontsize=10, color="#496978"
)
fig.savefig(D / "resonance.png", dpi=165, facecolor="white")
