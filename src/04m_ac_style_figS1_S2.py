# -*- coding: utf-8 -*-
"""
Analytical Chemistry (ACS) House-Style Supporting Figures S1 and S2.

Matches main Figures 1-6 visual style exactly:
  - 7.4 in double-column width, Arial sans-serif, 600 DPI PNG + vector PDF (fonttype 42)
  - Restrained ACS palette: Prussian navy (#1B4965), brick (#B83A2D), teal (#2A7B6F),
    ochre (#C4841D), steel (#5C83A3), slate (#8FA6BC), muted gray (#5E666E)
  - ZERO floating text boxes, ZERO leader-line callout arrows, ZERO grid clutter,
    frameless legends, tight objective axes.
"""

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
OUT_DIR = BASE_DIR / "figures" / "ac_style_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "font.size": 8.0,
    "axes.labelsize": 7.5,
    "axes.titlesize": 7.6,
    "xtick.labelsize": 6.6,
    "ytick.labelsize": 6.6,
    "legend.fontsize": 6.4,
    "axes.linewidth": 0.72,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 2.4,
    "ytick.major.size": 2.4,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "axes.edgecolor": "#222222",
    "xtick.color": "#222222",
    "ytick.color": "#222222",
    "text.color": "#1A1A1A",
    "axes.labelcolor": "#1A1A1A",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

NAVY = "#1B4965"
BRICK = "#B83A2D"
TEAL = "#2A7B6F"
OCHRE = "#C4841D"
STEEL = "#5C83A3"
SLATE = "#8FA6BC"
MUTED_GRAY = "#5E666E"


def style_open_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)


def add_panel_label(ax, label, x=-0.12, y=1.10):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=10.5,
            fontweight="bold", va="bottom", ha="left", color="#111111")


def build_fig_s1(master, v7):
    s2 = master["study2_5type_perturbation"]
    pb = v7["partB_unified_controlled_perturbation"]
    s4 = master["study4_real_paeonia"]
    pae_v7 = v7["partD_unified_paeonia_retraining"]

    fig = plt.figure(figsize=(7.4, 5.15))
    gs = gridspec.GridSpec(
        2, 1, figure=fig, height_ratios=[0.92, 1.08], hspace=0.52,
        left=0.075, right=0.985, top=0.885, bottom=0.10
    )

    # Panel A: Controlled five-factor perturbation curves (zero text boxes / leader lines)
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 5, subplot_spec=gs[0], wspace=0.14)
    p_specs = [
        ("rt_nonlinear", "Nonlinear RT warp"),
        ("intensity", "Intensity jitter"),
        ("noise", "Detector noise"),
        ("baseline", "Baseline drift"),
        ("combined", "All 4 combined"),
    ]
    curve_specs = [
        ("v7", "SC-PeakChain (Default, Norm)", "SC-PeakChain (Norm)", TEAL, "-o", 1.55, 3.2),
        ("v7", "SC-PeakChain (Raw)", "SC-PeakChain (Raw)", NAVY, "--^", 1.25, 3.1),
        ("v7", "Ablation: w/o edges (Norm)", "Edge-free set (Norm)", OCHRE, ":s", 1.20, 2.9),
        ("m", "1D-CNN (RT-Aligned)", "1D-CNN (Aligned)", STEEL, "-.v", 1.15, 2.9),
        ("m", "2D-CNN (DAD Map)", "2D-CNN", SLATE, "--d", 1.05, 2.8),
        ("m", "Single-Peak P02 (283.1 nm)", "P02 (Fixed)", MUTED_GRAY, ":D", 1.05, 2.6),
        ("m", "PLS-DA (CD-KWS 5-Wave)", "PLS-DA (5-Wave)", BRICK, ":x", 1.15, 3.2),
    ]

    for idx_p, (pk, ttl) in enumerate(p_specs):
        ax = fig.add_subplot(gs_top[idx_p])
        for src, mkey, mlbl, col, sty, lw, ms in curve_specs:
            if src == "v7":
                ys = [pb[mkey]["clean"]["f1_mean"]] + [pb[mkey]["perturb"][pk][sv]["f1_mean"] for sv in ["low", "medium", "high"]]
            else:
                ys = [s2["clean"][mkey]["f1_mean"]] + [s2["perturbations"][pk][sv][mkey]["f1_mean"] for sv in ["low", "medium", "high"]]
            ax.plot(range(4), ys, sty, color=col, lw=lw, ms=ms, label=mlbl)

        ax.set_xticks(range(4))
        ax.set_xticklabels(["Clean", "Low", "Med", "High"], fontsize=6.4)
        ax.set_xlim(-0.2, 3.2)
        ax.set_ylim(0.34, 1.05)
        ax.set_yticks([0.4, 0.6, 0.8, 1.0])
        ax.set_title(ttl, fontsize=7.3, fontweight="bold", pad=5)
        if idx_p == 0:
            ax.set_ylabel("Macro-F1 (15 splits)", fontsize=7.4)
            add_panel_label(ax, "A", x=-0.38, y=1.18)
        else:
            ax.set_yticklabels([])
        if idx_p == 2:
            ax.legend(
                loc="lower center", bbox_to_anchor=(0.50, 1.14),
                frameon=False, fontsize=6.3, ncol=4, columnspacing=0.9, handlelength=2.1
            )
        style_open_axes(ax)

    # Panel B: Paeonia cross-dataset retraining (zero text boxes / leader lines)
    axB = fig.add_subplot(gs[1])
    specs = [
        ("P13\n(Fixed)", "m", "Single-Peak P13 (229.8 nm)"),
        ("16-Peak LR\n(Fixed)", "m", "16-Peak Area + LR"),
        ("PLS-DA\n(5-Wave)", "m", "PLS-DA (CD-KWS 5-Wave)"),
        ("SVM-RBF\n(5-Wave)", "m", "SVM-RBF (CD-KWS)"),
        ("1D-CNN\n(Raw)", "m", "1D-CNN (Raw CD-KWS)"),
        ("1D-CNN\n(Aligned)", "m", "1D-CNN (RT-Aligned)"),
        ("2D-CNN\n(DAD Map)", "m", "2D-CNN (DAD Map)"),
        ("Edge-free\nset", "m", "Node-Only Peak-Set (0 MP)"),
        ("SC-PeakChain\n(Norm)", "v7", "SC-PeakChain (Default, Norm)"),
        ("SC-PeakChain\n(Raw)", "v7", "SC-PeakChain (Raw)"),
    ]
    xb = np.arange(len(specs))
    wb = 0.25
    bar_groups = [
        ("clean", "clean", "Clean (n = 30)", SLATE),
        ("combined_medium", "medium", "Medium combined drift", TEAL),
        ("combined_high", "high", "High combined drift (3% noise)", BRICK),
    ]
    for idx_r, (rk_m, rk_v7, lbl, col) in enumerate(bar_groups):
        ms = [s4[rk_m][mk]["f1_mean"] if src == "m" else pae_v7[mk][rk_v7]["f1_mean"] for _, src, mk in specs]
        ss = [s4[rk_m][mk]["f1_std"] if src == "m" else pae_v7[mk][rk_v7]["f1_std"] for _, src, mk in specs]
        offs = (idx_r - 1) * wb
        axB.bar(
            xb + offs, ms, width=wb, yerr=ss, capsize=1.5, color=col, alpha=0.92,
            edgecolor="white", lw=0.4, label=lbl, error_kw=dict(lw=0.65, ecolor="#333333")
        )
        if idx_r in (1, 2):
            for xi in (0, 5, 9):
                dx = -0.025 if (xi == 5 and idx_r == 1) else (0.025 if (xi == 5 and idx_r == 2) else 0.0)
                axB.text(
                    xi + offs + dx, ms[xi] + ss[xi] + 0.018, f"{ms[xi]:.2f}",
                    ha="center", va="bottom", fontsize=5.7, color="#222222"
                )

    axB.axvline(6.5, color="#888888", ls=":", lw=0.75)
    axB.set_xticks(xb)
    axB.set_xticklabels([s[0] for s in specs], fontsize=6.0)
    axB.set_ylabel(r"Macro-F1 ($\mathit{Paeonia}$, 3 × 5-fold CV)", fontsize=7.4)
    axB.set_ylim(0.0, 1.15)
    axB.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axB.legend(loc="lower center", bbox_to_anchor=(0.50, 1.01), frameon=False, fontsize=6.6, ncol=3, columnspacing=1.2)
    style_open_axes(axB)
    add_panel_label(axB, "B", x=-0.075, y=1.06)

    for ext in ("png", "pdf"):
        out = OUT_DIR / f"Figure_S1_Perturbation_and_Paeonia.{ext}"
        fig.savefig(out, dpi=600)
        print(f"Saved {out.name}")
    plt.close(fig)


def build_fig_s2(v7):
    pc = v7["partC_unified_interpretability_local_gnn"]
    att_ep = v7["partA_cross_epoch_zgc_attention"]
    fid = pc["fidelity_plus_curves"]

    fig = plt.figure(figsize=(7.4, 2.85))
    gs = gridspec.GridSpec(
        1, 2, figure=fig, wspace=0.28,
        left=0.075, right=0.985, top=0.84, bottom=0.17
    )

    # Panel A: Fidelity+ node-masking sensitivity (zero text boxes / leader lines)
    axA = fig.add_subplot(gs[0])
    keys = sorted(fid.keys(), key=float)
    fracs = [float(k) * 100.0 for k in keys]
    top_p = [fid[k]["top_prob_mean"] for k in keys]
    rnd_p = [fid[k]["rand_prob_mean"] for k in keys]
    top_a = [fid[k]["top_acc_mean"] for k in keys]
    rnd_a = [fid[k]["rand_acc_mean"] for k in keys]

    axA.plot(fracs, top_p, "-o", color=BRICK, lw=1.6, ms=3.8, label="Top-|IG| masked: probability")
    axA.plot(fracs, rnd_p, "--s", color=NAVY, lw=1.25, ms=3.4, label="Random masked (10×): probability")
    axA.plot(fracs, top_a, ":^", color=OCHRE, lw=1.25, ms=3.5, label="Top-|IG| masked: accuracy")
    axA.plot(fracs, rnd_a, ":d", color=SLATE, lw=1.15, ms=3.2, label="Random masked (10×): accuracy")
    axA.fill_between(fracs, top_p, rnd_p, color=BRICK, alpha=0.08, linewidth=0)

    axA.set_xlabel("Masked peak nodes (%)", fontsize=7.4)
    axA.set_ylabel("Mean true-class probability / accuracy", fontsize=7.4)
    axA.set_xlim(-2, 52)
    axA.set_xticks([0, 10, 20, 30, 40, 50])
    axA.set_ylim(0.58, 1.03)
    axA.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])
    axA.legend(loc="lower left", frameon=False, fontsize=6.1, handlelength=2.2)
    style_open_axes(axA)
    add_panel_label(axA, "A", x=-0.16, y=1.06)

    # Panel B: Gated attention allocation across six months (zero text boxes / leader lines)
    axB = fig.add_subplot(gs[1])
    ep_order = [
        ("Spring_Train", "Spring\n(n = 15)"),
        ("Winter", "Winter\n(n = 45)"),
        ("Conc_2.4x", "Conc. ZGC\n(n = 18)"),
        ("Apr16", "April\n(n = 16)"),
        ("Summer", "Summer\n(n = 15)"),
    ]
    xd = np.arange(len(ep_order))
    early_m = [att_ep[k]["early_polar_attn_mean"] * 100.0 for k, _ in ep_order]
    endog_m = [att_ep[k]["endogenous_attn_mean"] * 100.0 for k, _ in ep_order]

    axB.bar(xd, early_m, width=0.52, color=BRICK, alpha=0.88, edgecolor="white", lw=0.5, label="Early polar (RT < 2.0 min)")
    axB.bar(xd, endog_m, bottom=early_m, width=0.52, color=NAVY, alpha=0.85, edgecolor="white", lw=0.5, label="Endogenous (RT ≥ 2.0 min)")
    for i, (em, nm) in enumerate(zip(early_m, endog_m)):
        axB.text(i, em / 2.0, f"{em:.1f}%", ha="center", va="center", fontsize=6.5, fontweight="bold", color="white")
        if nm >= 7.0:
            axB.text(i, em + nm / 2.0, f"{nm:.1f}%", ha="center", va="center", fontsize=6.2, fontweight="bold", color="white")

    axB.set_xticks(xd)
    axB.set_xticklabels([lbl for _, lbl in ep_order], fontsize=6.5)
    axB.set_ylabel("Mean attention allocation on ZGC (%)", fontsize=7.4)
    axB.set_ylim(0, 106)
    axB.set_yticks([0, 20, 40, 60, 80, 100])
    axB.legend(loc="lower center", bbox_to_anchor=(0.50, 1.02), frameon=False, fontsize=6.3, ncol=2, columnspacing=1.0)
    style_open_axes(axB)
    add_panel_label(axB, "B", x=-0.16, y=1.06)

    for ext in ("png", "pdf"):
        out = OUT_DIR / f"Figure_S2_Masking_and_Attention.{ext}"
        fig.savefig(out, dpi=600)
        print(f"Saved {out.name}")
    plt.close(fig)


def main():
    master = json.loads((RESULTS_DIR / "master_benchmark_results.json").read_text(encoding="utf-8"))
    v7 = json.loads((RESULTS_DIR / "v7_unified_sc_peakchain_results.json").read_text(encoding="utf-8"))
    build_fig_s1(master, v7)
    build_fig_s2(v7)


if __name__ == "__main__":
    main()
