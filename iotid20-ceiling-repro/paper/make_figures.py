"""Figures for the LNCS paper. Reads numbers.json / ceiling_by_featureset.json (from the result JSONs)."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

N = json.load(open("numbers.json"))
C = json.load(open("ceiling_by_featureset.json"))["feature_sets"]
PAPER = {"binary": 99.60, "type": 98.15, "subtype": 86.76}
TASKS = [("binary", "Normal vs. attack"), ("type", "Attack type (5 classes)"),
         ("subtype", "Attack subtype (9 classes)")]
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6,
                     "font.family": "DejaVu Sans", "pdf.fonttype": 42})

# ---------- Figure 1: where each accuracy sits relative to the ceilings (dot plot) ----------
fig, axes = plt.subplots(3, 1, figsize=(4.8, 4.3))
for ax, (t, title) in zip(axes, TASKS):
    rows = [("Qaddos et al. (reported)", PAPER[t], None, "paper"),
            ("RF, Protocol A (paper's)", *N[f"{t}|A|rf"]["acc"], "ours"),
            ("RF, Protocol B", *N[f"{t}|B|rf"]["acc"], "ours"),
            ("RF, Protocol D", *N[f"{t}|D|rf"]["acc"], "ours"),
            ("CNN-GRU, Protocol A*", N[f"{t}|A|cnngru"]["acc"][0], None, "ours")]
    ys = list(range(len(rows)))[::-1]
    c_flow = C["all_flow"][t]["accuracy_ceiling_pct"]
    c_port = C["flow+ports"][t]["accuracy_ceiling_pct"]
    lo = min(r[1] for r in rows) - 3
    hi = 100.6
    ax.axvspan(c_flow, hi, color="#f1f0ec", zorder=0, lw=0)
    ax.axvline(c_flow, color=INK2, lw=1.0, ls="--", zorder=1)
    if t != "binary":
        ax.axvline(c_port, color=INK2, lw=0.9, ls=":", zorder=1)
    for y, (lab, v, sd, kind) in zip(ys, rows):
        if kind == "paper":
            ax.plot(v, y, "o", ms=6, mfc="white", mec=INK, mew=1.2, zorder=3)
        else:
            ax.errorbar(v, y, xerr=sd if sd else None, fmt="o", ms=5, color=BLUE,
                        ecolor=BLUE, elinewidth=1, capsize=2, zorder=3)
        ax.text(v + (hi - lo) * 0.012, y + 0.18, f"{v:.2f}", fontsize=6.5, color=INK, va="bottom")
    ax.set_yticks(ys, [r[0] for r in rows], fontsize=6.8)
    ax.set_xlim(lo, hi)
    ax.set_ylim(-0.9, len(rows) - 0.1)
    ax.set_title(title, fontsize=8, loc="left", color=INK, pad=3)
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[-1].set_xlabel("Test accuracy (%)")
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
handles = [Line2D([], [], color=INK2, ls="--", lw=1.0, label="ceiling, 76 flow features"),
           Line2D([], [], color=INK2, ls=":", lw=0.9, label="ceiling, + ports & protocol"),
           Patch(facecolor="#f1f0ec", edgecolor="none", label="above flow-feature ceiling")]
fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=6.5, frameon=False,
           bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(h_pad=0.6, rect=(0, 0, 1, 0.965))
fig.savefig("fig_accuracy_vs_ceiling.pdf")
fig.savefig("fig_accuracy_vs_ceiling.png", dpi=200)

# ---------- Figure 2: macro-F1 under Protocols A / B / D (grouped bars, RF, 5 seeds) ----------
fig, ax = plt.subplots(figsize=(4.8, 2.3))
prot = [("A", "A: oversample, then split (paper)", BLUE, ""),
        ("B", "B: split, then oversample train", ORANGE, "////"),
        ("D", "D: B + split by feature vector", AQUA, "\\\\\\\\")]
w, gap = 0.26, 0.02
plt.rcParams["hatch.linewidth"] = 0.6
for i, (p, lab, col, hatch) in enumerate(prot):
    xs, vs, sds = [], [], []
    for j, (t, _) in enumerate(TASKS):
        m, sd = N[f"{t}|{p}|rf"]["mf1"]
        xs.append(j + (i - 1) * (w + gap)); vs.append(m); sds.append(sd)
    ax.bar(xs, vs, width=w, color=col, edgecolor="white", linewidth=0, hatch=hatch, label=lab,
           zorder=2)
    ax.errorbar(xs, vs, yerr=sds, fmt="none", ecolor=INK, elinewidth=0.8, capsize=2, zorder=3)
    for x, v, sd in zip(xs, vs, sds):
        ax.text(x, v + sd + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=6.3, color=INK)
ax.set_xticks(range(3), ["Normal vs. attack", "Attack type", "Attack subtype"])
ax.set_ylabel("Macro-F1 (%)")
ax.set_ylim(0, 108)
ax.grid(axis="y", color=GRID, lw=0.5)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(fontsize=6.5, frameon=False, loc="upper right", ncol=1)
fig.tight_layout()
fig.savefig("fig_protocols_macroF1.pdf")
fig.savefig("fig_protocols_macroF1.png", dpi=200)
print("ok")
