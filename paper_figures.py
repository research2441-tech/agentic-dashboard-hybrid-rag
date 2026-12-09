"""Regenerates the article figures that are not produced inside the notebook run itself:
Fig. 1 (framework schematic) and Fig. 4 (measured results, read from results_table8_measured.csv).
Usage: python paper_figures.py   (writes fig1_framework.png and fig4_results.png next to this file)"""
import csv, math
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({"font.family": "DejaVu Sans", "savefig.dpi": 300})
EDGE, RED = "#334155", "#b91c1c"
def box(ax, x, y, w, h, title, body="", fc="#eef2f7", tsize=9, bsize=7.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=fc, ec=EDGE, lw=0.8))
    if body:
        ax.text(x + w/2, y + h - 0.10, title, ha="center", va="top", fontsize=tsize, weight="bold")
        ax.text(x + w/2, y + h - 0.34, body, ha="center", va="top", fontsize=bsize, linespacing=1.35)
    else:
        ax.text(x + w/2, y + h/2, title, ha="center", va="center", fontsize=tsize, weight="bold")
def arrow(ax, p, q, color=EDGE, lw=1.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=10, color=color, lw=lw, shrinkA=0, shrinkB=0))
def path_arrow(ax, pts, color=RED, lw=1.0):
    xs, ys = zip(*pts); ax.plot(xs, ys, color=color, lw=lw); arrow(ax, pts[-2], pts[-1], color=color, lw=lw)
def canvas(w, h):
    fig = plt.figure(figsize=(w, h)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off"); return fig, ax
def layer(ax, x, y, w, h, title, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec="#64748b", lw=0.8, ls=(0, (4, 2))))
    ax.text(x + 0.12, y + h - 0.10, title, ha="left", va="top", fontsize=8, weight="bold", color="#334155")

def draw_p3_fig1(path="fig1_framework.png"):
    W, H = 6.3, 7.0
    fig, ax = canvas(W, H)
    C = {"in": "#fdf3c4", "s1": "#dbeafe", "s2": "#e0e7ff", "s3": "#dcfce7", "s4": "#fee2e2", "s5": "#f3e8ff", "out": "#fdf3c4"}
    L, LW, R, RW, h = 0.42, 2.10, 2.85, 3.38, 0.80
    rows = [
     ("in",  "User natural-language query Q", "", "Example: “Why did revenue in the South\nregion drop last month?”"),
     ("s1",  "Stage 1  Intent & Preprocessing", "ReAct state machine", "Thought / action / observation loop (Tₘₐₓ = 5)\nplan J_plan = {D, p_route, entities, constraints}\np_route over SQL, RAG and hybrid retrieval"),
     ("s2",  "Stage 2  Schema Traversal", "H-RGCN + Steiner tree", "node scores S(v, Q) on the knowledge graph\nselected nodes with S(v, Q) ≥ τ_node\nconnected sub-schema G_sub (no cartesian joins)"),
     ("s3",  "Stage 3  Hybrid Retrieval", "grammar-masked SQL + vector RAG", "Y_SQL decoded under the grammar mask z′ = z + M\ntop-K passages D_unstruct (FAISS HNSW, cosine)\npayload P_hybrid = ⟨D_struct, D_unstruct⟩"),
     ("s4",  "Stage 4  Sandboxed Execution", "read-only sandbox + PPO repair", "reward R ∈ {+1, −0.2, −0.5, −1}\nerror message E_t returned to the repair policy\nrepeat until R = +1 or the loop limit"),
     ("s5",  "Stage 5  Visualization & Story", "profiling + Vega-Lite synthesis", "column profile ⟨type, cardinality, skew, time⟩\nmark f_mark, log scale when skew > 2\nz-scores and Δ_rel ground the narrative"),
     ("out", "Dashboard output", "", "chart, grounded data story and\nproactive follow-up questions"),
    ]
    top = H - 0.15; gap = (H - 0.3 - len(rows) * h) / (len(rows) - 1); ys = []
    for i, (k, t, sub, detail) in enumerate(rows):
        y = top - h - i * (h + gap); ys.append(y)
        box(ax, L, y, LW, h, t, sub, fc=C[k], tsize=8.5, bsize=8)
        ax.add_patch(FancyBboxPatch((R, y), RW, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc="white", ec=EDGE, lw=0.6, ls=(0, (3, 2))))
        ax.text(R + 0.10, y + h/2, detail, ha="left", va="center", fontsize=7.5, linespacing=1.4)
        arrow(ax, (L + LW + 0.04, y + h/2), (R - 0.04, y + h/2), color="#94a3b8", lw=0.8)
        if i: arrow(ax, (L + LW/2, ys[i-1] - 0.02), (L + LW/2, y + h + 0.02))
    xl = L - 0.20
    path_arrow(ax, [(L - 0.02, ys[4] + h/2), (xl, ys[4] + h/2), (xl, ys[3] + h/2), (L - 0.03, ys[3] + h/2)])
    ax.text(xl - 0.05, (ys[3] + ys[4]) / 2 + h/2, "repair", rotation=90, ha="right", va="center", fontsize=7, color=RED)
    fig.savefig(path); return fig

def draw_p3_fig4(M, path="fig4_results.png"):
    """M[system] = dict(EX_BIRD=%, EX_ENT=%, ZEC=% or nan, QID=score or nan), in the order of the five systems"""
    import numpy as np
    from matplotlib.patches import Patch
    names = list(M); short = ["Vanilla\nLLM", "RAT-SQL +\nCodeLlama", "LangChain\nAgent", "RAG-Driven\nNL2SQL", "Proposed\nAgentic"]
    cols = ["#94a3b8", "#a78bfa", "#f59e0b", "#38bdf8", "#16a34a"]
    g = lambda k: [M[n].get(k, float("nan")) for n in names]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3)); x = np.arange(5); w = 0.38
    for off, vals, hatch in ((-w/2, g("EX_BIRD"), None), (w/2, g("EX_ENT"), "///")):
        bars = ax[0].bar(x + off, np.nan_to_num(vals), w, color=cols, edgecolor="k", lw=.6, hatch=hatch)
        for b, v in zip(bars, vals): ax[0].text(b.get_x() + b.get_width()/2, (0 if np.isnan(v) else v) + 1, f"{v:.1f}", ha="center", fontsize=8)
    ax[0].set_ylim(0, 50); ax[0].set_ylabel("Execution accuracy (%)"); ax[0].set_title("(a) Execution Accuracy")
    ax[0].legend(handles=[Patch(fc="white", ec="k", label="BIRD dev"), Patch(fc="white", ec="k", hatch="///", label="Enterprise-Hybrid")], fontsize=8, loc="upper left", frameon=False)
    for a, key, yl, lim, fmt in ((ax[1], "ZEC", "Zero-error charts (%)", 112, "{:.1f}"), (ax[2], "QID", "Judge score (1–5)", 5.3, "{:.2f}")):
        for i, v in enumerate(g(key)):
            if np.isnan(v): a.text(i, lim * 0.02, "N/A", ha="center", fontsize=8)
            else: a.bar(i, v, 0.62, color=cols[i], edgecolor="k", lw=.6); a.text(i, v + lim * 0.015, fmt.format(v), ha="center", fontsize=8)
        a.set_ylim(0, lim); a.set_ylabel(yl)
    ax[1].set_title("(b) Zero-Error Chart Production"); ax[2].set_title("(c) Qualitative Insight Delivery")
    for a in ax:
        a.set_xticks(x); a.set_xticklabels(short, fontsize=8); a.grid(axis="y", alpha=.3); a.set_axisbelow(True); a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(path); return fig

if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    rows = list(csv.DictReader(open(here / "results_table8_measured.csv", encoding="utf-8")))
    num = lambda s: float(s) if s not in ("", None) else math.nan
    M = {r["system"]: dict(EX_BIRD=num(r["ex_bird_pct"]), EX_ENT=num(r["ex_enterprise_pct"]), ZEC=num(r["zec_pct"]), QID=num(r["qid_judge_1_to_5"])) for r in rows}
    draw_p3_fig1(str(here / "fig1_framework.png"))
    draw_p3_fig4(M, str(here / "fig4_results.png"))
    print("wrote fig1_framework.png and fig4_results.png")
