"""Generate publication-quality showcase figures for CASMI 2026 README, Kaggle Writeup, and Showcase Notebook."""
from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


def _apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#fafbfd",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 1.0,
        "axes.grid": True,
        "grid.color": "#e2e8f0",
        "grid.linestyle": "--",
        "grid.alpha": 0.75,
        "font.family": "DejaVu Sans",
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
    })


def plot_lb_progression(save_path: Path | None = None, show: bool = False) -> None:
    """Plot Private LB progression against medal lines and Public-vs-Private inversion."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8), gridspec_kw={"width_ratios": [1.05, 1.0]})
    fig.subplots_adjust(wspace=0.24, top=0.84, bottom=0.14, left=0.06, right=0.97)

    labels = ["e001\nBaseline", "e004 v4\n5090 ICE", "e004 v2\n5090 GL+ICE", "e005\n+V14+V18", "e006\nFull 24m", "e008 v3\nPruned"]
    pub = [0.520, 0.527, 0.529, 0.529, 0.530, 0.531]
    priv = [0.363, 0.375, 0.375, 0.376, 0.382, 0.372]
    colors = ["#94a3b8", "#60a5fa", "#3b82f6", "#2563eb", "#059669", "#e11d48"]
    edges = ["#64748b", "#2563eb", "#1d4ed8", "#1e40af", "#064e3b", "#9f1239"]

    x = np.arange(len(labels))
    bars = ax1.bar(x, priv, width=0.58, color=colors, edgecolor=edges, linewidth=1.4, zorder=3)
    ax1.axhline(0.382, color="#047857", linestyle="--", linewidth=1.6, zorder=2, label="Top-5% Silver Cutoff (#371 = 0.382)")
    ax1.axhline(0.374, color="#b45309", linestyle=":", linewidth=1.6, zorder=2, label="Top-10% Bronze Cutoff (#742 = 0.374)")

    for xi, (b, val) in enumerate(zip(bars, priv)):
        fw = "bold" if xi == 4 else "semibold"
        col = "#064e3b" if xi == 4 else ("#9f1239" if xi == 5 else "#1e293b")
        ax1.text(b.get_x() + b.get_width() / 2, val + 0.0007, f"{val:.3f}", ha="center", va="bottom", fontsize=9.8, fontweight=fw, color=col)

    ax1.legend(loc="upper left", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=8.8)

    ax1.annotate(
        "e006 vs e008:\n+0.010 Private Win",
        xy=(5, 0.3765),
        xytext=(4.35, 0.3868),
        ha="center",
        va="center",
        fontsize=9.0,
        fontweight="bold",
        color="#065f46",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ecfdf5", edgecolor="#059669", linewidth=1.2),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.5, connectionstyle="arc3,rad=-0.18"),
        zorder=5,
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0.356, 0.3915)
    ax1.set_ylabel("Private LB MRR@25")
    ax1.set_title("Private LB Progression vs. Medal Cutoffs (7,425 Teams)", pad=10)
    ax1.set_axisbelow(True)

    # Right panel: Public vs Private scatter
    ax2.axhline(0.382, color="#047857", linestyle="--", linewidth=1.3, alpha=0.85, zorder=1)
    ax2.axhline(0.374, color="#b45309", linestyle=":", linewidth=1.3, alpha=0.85, zorder=1)
    for i, (px, py, c, ec) in enumerate(zip(pub, priv, colors, edges)):
        mk = "*" if i == 4 else "o"
        sz = 260 if i == 4 else 110
        ax2.scatter([px], [py], s=sz, c=c, edgecolors=ec, linewidths=1.5, marker=mk, zorder=4)

    offsets = [
        ("e001 (0.520, 0.363)", (12, 10), "left"),
        ("e004 v4 (0.527, 0.375)", (-14, 16), "right"),
        ("e004 v2 (0.529, 0.375)", (-16, -24), "right"),
        ("e005 (0.529, 0.376)", (-18, 22), "right"),
        ("e006 Gold Final\n(0.530, 0.382)", (-16, 14), "right"),
        ("e008 v3\n(0.531, 0.372)", (-14, -26), "right"),
    ]
    for (px, py), (txt, (dx, dy), ha_s) in zip(zip(pub, priv), offsets):
        fw = "bold" if "e006" in txt or "e008" in txt else "normal"
        col = "#064e3b" if "e006" in txt else ("#9f1239" if "e008" in txt else "#1e293b")
        ax2.annotate(
            txt,
            xy=(px, py),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha_s,
            va="center",
            fontsize=8.6,
            fontweight=fw,
            color=col,
            arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.9),
            zorder=5,
        )

    ax2.annotate(
        "",
        xy=(0.531, 0.3725),
        xytext=(0.530, 0.3814),
        arrowprops=dict(arrowstyle="->", color="#e11d48", lw=1.7, ls="--"),
        zorder=3,
    )
    ax2.text(
        0.5223,
        0.3842,
        "Public-vs-Private Inversion\nPruning 5090 CLIPv2/TCI + R1 Arms:\n+0.001 Public  |  -0.010 Private",
        fontsize=8.8,
        fontweight="bold",
        color="#881337",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#fff1f2", edgecolor="#e11d48", linewidth=1.1),
    )
    ax2.set_xlim(0.5185, 0.5326)
    ax2.set_ylim(0.360, 0.3895)
    ax2.set_xlabel("Public LB MRR@25")
    ax2.set_ylabel("Private LB MRR@25")
    ax2.set_title("Public vs. Private Generalization Trade-Off", pad=10)
    ax2.set_axisbelow(True)

    fig.suptitle("Enveda CASMI 2026 — Submission Progression & Empirical Generalization", fontsize=14.5, fontweight="bold", y=0.97)
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def plot_architecture_and_weights(save_path: Path | None = None, show: bool = False) -> None:
    """Plot e006 4-stage pipeline architecture diagram alongside polarity-aware weights."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.4), gridspec_kw={"width_ratios": [1.08, 1.0]})
    fig.subplots_adjust(wspace=0.22, top=0.86, bottom=0.11, left=0.03, right=0.97)

    # Left panel: clean 4-stage architecture diagram
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 10)
    ax1.axis("off")
    ax1.set_facecolor("#ffffff")
    ax1.set_title("e006 24-Model 4-Stage Pipeline", pad=10)

    def _box(x0, y0, w, h, title, body, fc, ec, title_col="#0f172a"):
        patch = mpatches.FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.05,rounding_size=0.16", facecolor=fc, edgecolor=ec, linewidth=1.5, zorder=2)
        ax1.add_patch(patch)
        ax1.text(x0 + w / 2, y0 + h - 0.14, title, ha="center", va="top", fontsize=9.4, fontweight="bold", color=title_col, zorder=3)
        ax1.text(x0 + w / 2, y0 + (h - 0.38) * 0.46, body, ha="center", va="center", fontsize=8.1, color="#334155", linespacing=1.30, zorder=3)

    _box(0.3, 8.40, 9.4, 1.35, "Stage 1 — timsTOF Forward Physics Base (e160 + KEEP1)", "Upstream Candidates + GLACIER timsTOF fold1 + RTX 5090 ICEBERG-IntenGNN Full\nStrict candidate deduplication & library match shielding (tau = 0.80–0.825)", "#eff6ff", "#3b82f6", "#1e3a8a")

    # Stage 2 container + 4 well-padded sub-blocks
    s2_bg = mpatches.FancyBboxPatch((0.3, 4.45), 9.4, 3.48, boxstyle="round,pad=0.05,rounding_size=0.16", facecolor="#f8fafc", edgecolor="#64748b", linewidth=1.4, zorder=1)
    ax1.add_patch(s2_bg)
    ax1.text(5.0, 7.78, "Stage 2 — 24 Orthogonal Models Across 11 Score Families", ha="center", va="top", fontsize=9.6, fontweight="bold", color="#0f172a", zorder=3)
    _box(0.55, 6.12, 4.25, 1.24, "4-DAG / RRKM Physics Suite", "V14 56ch DAG + V18 RRKM56 (Dual)\nV12 (v12c+v12b) + NeuralRRKM V1", "#ecfdf5", "#10b981", "#065f46")
    _box(5.20, 6.12, 4.25, 1.24, "Upstream Multi-Arch Core", "Cos8 (8 self-trained neural scorers)\nJN4 (V10 FwdFrag, V9, CP, V11)", "#eef2ff", "#6366f1", "#312e81")
    _box(0.55, 4.66, 4.25, 1.24, "RTX 5090 timsTOF Native", "MS2-CLIP v2 (2-seed full s1+s2)\nTimsCrossIso (2-seed full s1+s2)", "#fff7ed", "#f97316", "#7c2d12")
    _box(5.20, 4.66, 4.25, 1.24, "Structural & Fragmentation", "DreaMS-FP d3 + PhysBreak (5ST+5LGB)\nNPX Stereo-Free Decoy Trees", "#fdf4ff", "#c026d3", "#701a75")

    _box(0.3, 2.35, 9.4, 1.62, "Stage 3 — Polarity-Aware Cross-Family R1 Adjudicator", "Arm A: ICE-Blind JN4 4/4 Unanimous + Veto + Rescue   |   Arm B-NegDual: Neg/Dual Cross-Fam\nArm B-PosUnanimous v2: 7-Family Agreement w/ GLACIER Guard   |   Arm C-NPX: Decoy Override", "#fefce8", "#eab308", "#713f12")
    _box(0.3, 0.25, 9.4, 1.62, "Stage 4 — Family-Balanced wRRF + Bemis-Murcko Consensus (KEEP1=True)", "R2-25 Blend: 0.75 * Z_ens + 0.25 * wRRF(k=4) + 0.04 * Murcko Scaffold/Ring/Fsp3\nOfficial InChIKey14 Verification (400 rows, 0 invalid SMILES, strict R1 lock)", "#ecfeff", "#06b6d4", "#164e63")

    for y_top, y_bot in [(8.34, 7.99), (4.39, 4.03), (2.29, 1.93)]:
        ax1.annotate("", xy=(5.0, y_bot), xytext=(5.0, y_top), arrowprops=dict(arrowstyle="-|>", color="#334155", lw=1.8), zorder=4)

    # Right panel: Exact e006 polarity-aware family weights
    fams = [
        ("Cos8 (8 Neural Archs)", 0.19, 0.15),
        ("V14 Direct 56ch DAG", 0.15, 0.16),
        ("JN4 (V10/V9/CP/V11)", 0.16, 0.13),
        ("5090 TimsCrossIso (2x)", 0.09, 0.13),
        ("V18 Markov RRKM56", 0.10, 0.11),
        ("5090 MS2-CLIP v2 (2x)", 0.07, 0.11),
        ("V12 40ch DAG (2x)", 0.09, 0.07),
        ("NeuralRRKM V1", 0.06, 0.05),
        ("DreaMS-FP d3", 0.05, 0.05),
        ("PhysBreak (5ST+5LGB)", 0.02, 0.02),
        ("NPX Trees", 0.02, 0.02),
    ][::-1]
    y = np.arange(len(fams))
    h = 0.36
    w_pos = [f[1] for f in fams]
    w_neg = [f[2] for f in fams]
    names = [f[0] for f in fams]

    b1 = ax2.barh(y + h / 2, w_pos, height=h, color="#0284c7", edgecolor="#0369a1", label="pos_only molecules")
    b2 = ax2.barh(y - h / 2, w_neg, height=h, color="#d97706", edgecolor="#b45309", label="neg / dual-polarity molecules")

    for r, v in zip(b1, w_pos):
        ax2.text(v + 0.003, r.get_y() + r.get_height() / 2, f"{v:.2f}", va="center", ha="left", fontsize=8.3, color="#0c4a6e", fontweight="semibold")
    for r, v in zip(b2, w_neg):
        ax2.text(v + 0.003, r.get_y() + r.get_height() / 2, f"{v:.2f}", va="center", ha="left", fontsize=8.3, color="#78350f", fontweight="semibold")

    ax2.set_yticks(y)
    ax2.set_yticklabels(names, fontsize=9.2)
    ax2.set_xlim(0, 0.225)
    ax2.set_xlabel("Family Linear / wRRF Weight (Sum = 1.00)")
    ax2.set_title("e006 Polarity-Aware 11-Family R2-25 Weights", pad=10)
    ax2.legend(loc="lower right", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=9.2)
    ax2.set_axisbelow(True)

    fig.suptitle("CASMI 2026 e006 Gold Final — Pipeline Architecture & Family Weighting", fontsize=14.5, fontweight="bold", y=0.97)
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def plot_5090_cv_and_ablation(save_path: Path | None = None, show: bool = False) -> None:
    """Plot RTX 5090 timsTOF fine-tuning gains and Private LB component waterfall."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8), gridspec_kw={"width_ratios": [1.05, 1.0]})
    fig.subplots_adjust(wspace=0.22, top=0.84, bottom=0.18, left=0.06, right=0.97)

    # Left panel: RTX 5090 timsTOF CV improvements
    metrics = [
        "ICEBERG\nIsomer MRR\n(n=493)",
        "ICEBERG\nPairwise Acc\n(n=493)",
        "ICEBERG\nEntropy Sim\n(n=493)",
        "GLACIER\nIsomer MRR\n(n=500)",
        "GLACIER\nTop-1 Acc\n(n=500)",
        "GLACIER\nEntropy Sim\n(n=500)",
    ]
    pre = [0.737, 0.798, 0.354, 0.727, 0.574, 0.383]
    ft = [0.743, 0.816, 0.379, 0.752, 0.606, 0.424]
    deltas = ["+0.006", "+0.017", "+0.025", "+0.024", "+0.032", "+0.041"]

    x = np.arange(len(metrics))
    w = 0.36
    b_pre = ax1.bar(x - w / 2, pre, width=w, color="#94a3b8", edgecolor="#64748b", label="Epoch-0 Pretrained")
    b_ft = ax1.bar(x + w / 2, ft, width=w, color="#0284c7", edgecolor="#0369a1", label="timsTOF Fine-Tuned (Best)")

    for i, (bp, bf, pv, fv, dl) in enumerate(zip(b_pre, b_ft, pre, ft, deltas)):
        ax1.text(bp.get_x() + bp.get_width() / 2, pv + 0.008, f"{pv:.3f}", ha="center", va="bottom", fontsize=7.8, color="#475569")
        ax1.text(bf.get_x() + bf.get_width() / 2, fv + 0.008, f"{fv:.3f}", ha="center", va="bottom", fontsize=8.1, fontweight="bold", color="#0c4a6e")
        ax1.text(x[i], max(pv, fv) + 0.048, dl, ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#065f46",
                 bbox=dict(boxstyle="round,pad=0.2", facecolor="#ecfdf5", edgecolor="#10b981", lw=0.8))

    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics, fontsize=8.7)
    ax1.set_ylim(0.25, 0.94)
    ax1.set_ylabel("Validation Metric Score")
    ax1.set_title("Domain-Adapted timsTOF Physics Gains (Fold-1 Holdout)", pad=10)
    ax1.legend(loc="upper right", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=9.0)
    ax1.set_axisbelow(True)

    # Right panel: Private LB waterfall
    wf_labels = [
        "e001\nBaseline",
        "+5090 Base\n18-Model\n(e004 v2)",
        "+V14 DAG &\nV18 RRKM56\n(e005)",
        "+V12x2, RRKM1\n& Murcko\n(e006 Best)",
        "-CLIP/TCI/NPX\n& R1 Arms\n(e008 v3)",
    ]
    base_floor = 0.355
    bottoms = [base_floor, 0.363, 0.375, 0.376, 0.372]
    heights = [0.363 - base_floor, 0.012, 0.001, 0.006, 0.010]
    wf_cols = ["#94a3b8", "#3b82f6", "#2563eb", "#059669", "#e11d48"]
    wf_edge = ["#64748b", "#1d4ed8", "#1e40af", "#064e3b", "#9f1239"]
    wf_txt = ["0.363", "+0.012\n(0.375)", "+0.001\n(0.376)", "+0.006\n(0.382)", "-0.010\n(0.372)"]

    xw = np.arange(len(wf_labels))
    ax2.axhline(0.382, color="#047857", linestyle="--", linewidth=1.4, alpha=0.85, zorder=1)
    ax2.text(-0.35, 0.3825, "Top-5% Silver Line (0.382)", fontsize=8.8, fontweight="bold", color="#065f46")

    bars_w = ax2.bar(xw, heights, bottom=bottoms, width=0.56, color=wf_cols, edgecolor=wf_edge, linewidth=1.4, zorder=3)
    connectors = [(0, 0.363), (1, 0.375), (2, 0.376), (3, 0.382)]
    for idx_c, y_c in connectors:
        ax2.plot([idx_c + 0.28, idx_c + 0.72], [y_c, y_c], color="#64748b", linestyle=":", linewidth=1.3, zorder=2)

    for i, (bw, btm, h_v, lbl) in enumerate(zip(bars_w, bottoms, heights, wf_txt)):
        top_y = btm + h_v
        col = "#064e3b" if i == 3 else ("#9f1239" if i == 4 else "#1e293b")
        ax2.text(bw.get_x() + bw.get_width() / 2, top_y + 0.0008, lbl, ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=col)

    ax2.set_xticks(xw)
    ax2.set_xticklabels(wf_labels, fontsize=8.7)
    ax2.set_ylim(0.355, 0.3895)
    ax2.set_ylabel("Private LB MRR@25")
    ax2.set_title("Private LB Incremental Waterfall & e008 Pruning Drop", pad=10)
    ax2.set_axisbelow(True)

    fig.suptitle("CASMI 2026 — Local Validation Improvements & Private LB Component Attribution", fontsize=14.5, fontweight="bold", y=0.97)
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def main() -> None:
    assets_dir = Path(__file__).resolve().parent.parent / "docs" / "assets"
    p1 = assets_dir / "lb_progression_public_vs_private.png"
    p2 = assets_dir / "ensemble_architecture_and_weights.png"
    p3 = assets_dir / "rtx5090_cv_and_ablation.png"
    plot_lb_progression(save_path=p1, show=False)
    plot_architecture_and_weights(save_path=p2, show=False)
    plot_5090_cv_and_ablation(save_path=p3, show=False)
    for p in (p1, p2, p3):
        print(f"Generated {p} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
