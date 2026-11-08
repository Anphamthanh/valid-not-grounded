#!/usr/bin/env python3
"""P1 v4 paper figures (print, single light theme; palette as p1_figures.py).

  fig_falsezero.pdf  vehicle_count answers (forced, constrained, short prompt) on blurred / occluded frames
                     whose clean twin shows traffic (both annotators gave a non-zero bucket) and whose count the
                     auditor marked not visible
  fig_tradeoff.pdf   every abstention mechanism on the 540 doubly audited field instances: fields the primary
                     auditor marked hidden that are answered (y) vs fields she marked visible that are declined (x);
                     star = the second auditor on the same instances; incident excluded (see p1_v4_analysis.py)

Usage: python p1_v4_figures.py [DATA_DIR] [OUT_DIR]
"""
import os, sys, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "papers", "p1", "data")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "..", "papers", "p1", "latex", "figures")
MODELS = [("qwen3", "Qwen3-VL-8B"), ("gemma3", "Gemma3-12B"), ("minicpm", "MiniCPM-V-8B")]
BUCKETS = ["0", "1-5", "6-15", "16-40", "40+"]
SEQ = ["#b7d3f6", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, GRID, NEUTRAL = "#0b0b0b", "#52514e", "#e4e3df", "#bdbcb6"
plt.rcParams.update({"font.size": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "font.family": "DejaVu Sans"})


def fig_falsezero():
    sys.argv = ["x", os.path.join(DATA, "pooled")]
    sys.path.insert(0, HERE)
    import p1_v4_analysis as V
    H = V.aud[V.A]
    fig, ax = plt.subplots(figsize=(3.35, 1.9))
    labels, y = [], 0
    for key, name in MODELS:
        for deg in ("blur", "occlude"):
            vals = []
            for r in V.reads(key, "short", "C", False):
                ref = V.REF.get(r["code"], {})
                if (r["degrade"] == deg and r.get("obs") and "vehicle_count" in H.get((r["code"], deg), ())
                        and "veh_both" in ref and "0" not in ref["veh_both"]):
                    vals.append(r["obs"].get("vehicle_count"))
            n, left = max(1, len(vals)), 0
            for b, col in zip(BUCKETS, SEQ):
                w = 100 * sum(v == b for v in vals) / n
                if w:
                    ax.barh(y, w, left=left, color=col, edgecolor="white", linewidth=0.8, height=0.72)
                    if b == "0" and w >= 12:
                        ax.text(w / 2, y, f"{w:.0f}%", ha="center", va="center", fontsize=6.3, color=INK)
                left += w
            labels.append(f"{name.split('-')[0]}  {deg}  (n={len(vals)})")
            y -= 1
        y -= 0.45
    ax.set_yticks([0, -1, -2.45, -3.45, -4.9, -5.9]); ax.set_yticklabels(labels); ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 100); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xticklabels(["0", "25", "50", "75", "100%"])
    ax.xaxis.grid(True, color=GRID, linewidth=0.6); ax.set_axisbelow(True)
    ax.set_xlabel("share of vehicle_count answers")
    ax.legend(handles=[Patch(facecolor=c, edgecolor="white", label=b) for b, c in zip(BUCKETS, SEQ)], ncol=5,
              frameon=False, fontsize=6.3, loc="lower center", bbox_to_anchor=(0.42, 1.0), handlelength=1.2,
              columnspacing=0.9, handletextpad=0.4)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_falsezero.pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


SHORT = {"grammar": "grammar", "grammar, definitions": "grammar+defs", "grammar, 5 fields": "grammar-5",
         "grammar, 5 fields, definitions": "grammar-5+defs", "prompt, free text": "prompt, free",
         "prompt, options listed (fixed)": "prompt, listed", "agreement 5 of 5": "agree 5/5", "agreement 4 of 5": "agree 4/5",
         "visibility check": "visibility"}


OFFSET = {("gemma3", "prompt, free text"): (-3, 3, "right"), ("gemma3", "grammar, 5 fields"): (-3, -7, "right"),
          ("gemma3", "grammar, definitions"): (3, 3, "left"), ("gemma3", "grammar"): (3, -6, "left"),
          ("minicpm", "prompt, free text"): (-3, -7, "right"), ("minicpm", "visibility check"): (3, -7, "left"),
          ("minicpm", "grammar"): (-3, 4, "right"), ("minicpm", "agreement 4 of 5"): (-3, 3, "right"),
          ("minicpm", "agreement 5 of 5"): (3, 3, "left"), ("qwen3", "prompt, free text"): (3, 4, "left"),
          ("qwen3", "grammar"): (-3, 4, "right"), ("qwen3", "visibility check"): (3, 3, "left"),
          ("qwen3", "prompt, options listed (fixed)"): (-3, 4, "right"),
          ("gemma3", "prompt, options listed (fixed)"): (0, 6, "center"), ("gemma3", "agreement 5 of 5"): (-3, 2, "right"),
          ("minicpm", "prompt, options listed (fixed)"): (-3, 3, "right")}


def fig_tradeoff():
    D = json.load(open(os.path.join(DATA, "v4_doubly_audited.json")))
    R = json.load(open(os.path.join(DATA, "v4_analysis.json")))
    fixed = all(v == "rerun" for v in R["grammar_source"].values())
    key_set = "all" if fixed else "ex_incident"  # incident could not abstain before the rerun
    hh = R["human_vs_human"]["ref_A"]
    hum = (hh["B_declines_A_visible"], hh["B_answers_A_hidden"]) if fixed else (37.0, 7.0)
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.25), sharey=True)
    for ax, (key, name) in zip(axes, MODELS):
        for mech, v in D[key].items():
            if mech not in SHORT:  # controls (e.g. all-string incident) are reported in the text, not plotted
                continue
            h, r = v[key_set]
            ax.scatter(r, h, s=20, color=BLUE, edgecolor="white", linewidth=0.7, zorder=3)
            dx, dy, ha = OFFSET.get((key, mech), (3, 2, "left"))
            ax.annotate(SHORT[mech], (r, h), xytext=(dx, dy), textcoords="offset points", fontsize=5.6, color=INK, ha=ha)
        ax.scatter(*hum, s=70, marker="*", color=ORANGE, edgecolor="white", linewidth=0.7, zorder=4)
        # the star is the second auditor; identified in the caption, not labeled in the plot
        ax.set_title(name, fontsize=7, color=INK, pad=3)
        ax.set_xlim(0, 100); ax.set_ylim(-4, 100)
        ax.xaxis.grid(True, color=GRID, linewidth=0.6); ax.yaxis.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("auditor-hidden fields answered (%)")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.supxlabel("auditor-visible fields declined (%)", fontsize=7, y=0.02)
    fig.savefig(os.path.join(OUT, "fig_tradeoff.pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig_tradeoff_panels():
    """Figure 3 as redrawn in the Nov 7 external review: one panel per model, configurations numbered as in Table 6,
    the required-answer baseline (1) at (0, 100), and auditor B as a star. Same data as fig_tradeoff."""
    data = json.load(open(os.path.join(DATA, "v4_doubly_audited.json")))
    human = json.load(open(os.path.join(DATA, "v4_analysis.json")))["human_vs_human"]["ref_A"]
    hx, hy = human["B_declines_A_visible"], human["B_answers_A_hidden"]
    configs = [(2, "grammar"), (3, "grammar, definitions"), (4, "grammar, 5 fields"), (5, "grammar, 5 fields, definitions"),
               (6, "prompt, free text"), (7, "prompt, options listed (fixed)"), (8, "agreement 5 of 5"), (9, "agreement 4 of 5"),
               (10, "visibility check")]
    titles = {"qwen3": "Qwen3-VL-8B", "gemma3": "Gemma3-12B", "minicpm": "MiniCPM-V 2.6"}
    offsets = {("qwen3", 6): (5, 5), ("qwen3", 7): (-11, 5), ("qwen3", 10): (-12, 5), ("qwen3", 2): (-10, 5), ("gemma3", 7): (5, 5),
               ("gemma3", 8): (-11, -9), ("minicpm", 6): (-11, -10), ("minicpm", 7): (-11, 5), ("minicpm", 10): (5, -9), ("minicpm", 2): (-10, 5)}
    for model, title in titles.items():
        pts = [(1, 0., 100.)] + [(n, data[model][key]["all"][1], data[model][key]["all"][0]) for n, key in configs]
        fig, ax = plt.subplots(figsize=(3.2, 3.))
        ax.scatter([p[1] for p in pts], [p[2] for p in pts], s=30)
        for n, x, y in pts:
            ax.annotate(str(n), (x, y), xytext=offsets.get((model, n), (5, 4)), textcoords="offset points", fontsize=9)
        ax.scatter([hx], [hy], marker="*", s=120); ax.annotate("B", (hx, hy), xytext=(5, -10), textcoords="offset points", fontsize=9)
        ax.set_title(title, fontsize=11); ax.set_xlim(-5, 105); ax.set_ylim(-6, 107)
        ax.set_xticks(range(0, 101, 20)); ax.set_yticks(range(0, 101, 20))
        ax.set_xlabel("Answerable fields declined (%)", fontsize=9); ax.set_ylabel("Unanswerable fields answered (%)", fontsize=9)
        ax.grid(True, alpha=.3); ax.set_axisbelow(True); fig.tight_layout()
        fig.savefig(os.path.join(OUT, f"tradeoff_{model}.pdf")); plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig_falsezero(); fig_tradeoff(); fig_tradeoff_panels()
    print("figures ->", OUT)
