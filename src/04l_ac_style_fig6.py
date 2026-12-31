# -*- coding: utf-8 -*-
"""
Analytical Chemistry (ACS) House-Style Figure 6:
Chemical Attribution (Peak & Local Edge Signed IG) and Computational Applicability Boundaries
(20-Fold Intensity Sweep & Marker-Spiking Challenge).

Strict ACS visual parity with Figures 1-5:
  - 7.4 in double-column width, Arial sans-serif, PDF fonttype 42
  - Restrained Prussian navy (#1B4965), brick (#B83A2D), teal (#2A7B6F), slate (#8FA6BC), ochre (#C4841D)
  - Zero colored callout boxes, zero rainbow bars, crisp frameless legends
  - Panel order A -> B -> C -> D aligned 1-to-1 with Section 3.6 prose
"""

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
OUT_DIR = BASE_DIR / "figures" / "ac_style_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Exact shared ACS Analytical Chemistry typography & axis defaults (identical to Figs. 1-5)
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "font.size": 8.0,
    "axes.labelsize": 7.3,
    "axes.titlesize": 7.6,
    "xtick.labelsize": 6.2,
    "ytick.labelsize": 6.2,
    "legend.fontsize": 5.7,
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

# Exact shared restrained ACS palette (identical to Figs. 1-5)
NAVY = "#1B4965"
BRICK = "#B83A2D"
TEAL = "#2A7B6F"
OCHRE = "#C4841D"
SLATE = "#8FA6BC"
STEEL = "#5C83A3"
LIGHT_BRICK = "#D98A82"
CHARCOAL = "#1F1F1F"
MUTED_GRAY = "#5E666E"

PEAK_LABELS = {
    "P01": "P01† (1.36 min)",
    "P02": "P02† (put. 5-HMF)",
    "P03": "P03 (2.86 min)",
    "P04": "P04 (3.27 min)",
    "P05": "P05 (4.39 min)",
    "P06": "P06 (5.18 min)",
    "P07": "P07 (5.57 min)",
    "P08": "P08 (5.89 min)",
    "P09": "P09* liq. apioside",
    "P14": "P14* isoliquiritin",
    "P16": "P16 (10.97 min)",
    "P17": "P17* liquiritigenin",
}


def style_open_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)


def build_fig6_ac():
    v7 = json.loads((RESULTS_DIR / "v7_unified_sc_peakchain_results.json").read_text(encoding="utf-8"))
    v8 = json.loads((RESULTS_DIR / "v8_new_analyses.json").read_text(encoding="utf-8"))

    pc = v7["partC_unified_interpretability_local_gnn"]
    peaks_top = pc["top_peaks_signed_ig"][:12]
    et_pct = pc["edge_type_attribution_pct"]
    c5b = v8["part4a_canonical_5band_edge_attribution"]
    sw = v8["part3a_symmetric_concentration_sweep"]
    ad = v8["part3b_exogenous_5hmf_spiking"]

    fig = plt.figure(figsize=(7.4, 6.95))
    outer = gridspec.GridSpec(
        2, 2, figure=fig,
        left=0.140, right=0.978, top=0.942, bottom=0.072,
        hspace=0.40, wspace=0.40,
        height_ratios=[1.02, 1.00],
        width_ratios=[1.00, 1.04],
    )

    # =========================================================================
    # PANEL A: Bidirectional Peak Attribution (Signed Integrated Gradients)
    # =========================================================================
    axA = fig.add_subplot(outer[0, 0])
    peaks_plot = list(reversed(peaks_top))
    ylbls_a = [PEAK_LABELS.get(r["Peak_ID"], f"{r['Peak_ID']} ({r['RT_min']:.2f} min)") for r in peaks_plot]
    vals_a = [r["signed_ig_mean"] for r in peaks_plot]
    ya = np.arange(len(peaks_plot))

    axA.axvline(0.0, color="#333333", lw=0.75, zorder=2)
    axA.barh(
        ya, vals_a, height=0.64,
        color=[BRICK if v > 0 else NAVY for v in vals_a],
        edgecolor="none", zorder=3,
    )
    for i, v in enumerate(vals_a):
        axA.text(
            v + (0.014 if v >= 0 else -0.014), i, f"{v:+.3f}",
            va="center", ha="left" if v >= 0 else "right",
            fontsize=5.25,
            fontweight="bold" if abs(v) >= 0.20 else "normal",
            color=BRICK if v > 0 else NAVY,
        )

    axA.set_yticks(ya)
    axA.set_yticklabels(ylbls_a, fontsize=5.8)
    axA.set_xlim(-0.38, 0.67)
    axA.set_xticks([-0.2, 0.0, 0.2, 0.4, 0.6])
    axA.set_xlabel("Mean signed IG (target = ZGC)", fontsize=7.0, labelpad=2.0)
    axA.set_title("Bidirectional peak attribution (held-out ref.)", fontsize=7.1, pad=5.0, color=CHARCOAL)
    leg_a = [
        Patch(facecolor=BRICK, edgecolor="none", label="+IG (ZGC)"),
        Patch(facecolor=NAVY, edgecolor="none", label="−IG (GC)"),
    ]
    axA.legend(
        handles=leg_a, loc="lower right", frameon=False, fontsize=5.6,
        handlelength=1.0, handletextpad=0.35, labelspacing=0.25,
    )
    style_open_axes(axA)

    # =========================================================================
    # PANEL B: Canonical 5-Band Local Edge Attribution (Held-Out vs. 124 Repeat)
    # =========================================================================
    axB = fig.add_subplot(outer[0, 1])
    oof_bp = c5b["oof_repeat1_canonical_5band_abs"]
    ext_bp = c5b["ext124_locked5wave_band_pairs_abs"]
    tot_oof = sum(oof_bp.values()) + 1e-12
    tot_ext = sum(ext_bp.values()) + 1e-12

    top_pairs = list(oof_bp.keys())[:8]
    if not any("246 nm" in k for k in top_pairs):
        for k in oof_bp:
            if "246 nm" in k:
                top_pairs[-1] = k
                break
    top_pairs = list(reversed(top_pairs))
    yb = np.arange(len(top_pairs))
    hb = 0.36
    oof_pcts = [100.0 * oof_bp.get(k, 0.0) / tot_oof for k in top_pairs]
    ext_pcts = [100.0 * ext_bp.get(k, 0.0) / tot_ext for k in top_pairs]

    lbls_b = []
    for k in top_pairs:
        a, b = k.replace(" nm", "").split("–")
        lbls_b.append(f"{a} nm (T0)" if a == b else f"{a}↔{b} nm (T1)")

    axB.barh(yb + hb / 2, oof_pcts, height=hb, color=NAVY, edgecolor="none", label="Held-out ref.", zorder=3)
    axB.barh(yb - hb / 2, ext_pcts, height=hb, color=TEAL, edgecolor="none", label="124 repeat runs", zorder=3)
    for i, (ov, ev) in enumerate(zip(oof_pcts, ext_pcts)):
        axB.text(
            max(ov, ev) + 0.65, i, f"{ov:.1f} / {ev:.1f}%",
            va="center", ha="left", fontsize=5.15, color=CHARCOAL,
        )

    axB.text(
        0.98, 0.06,
        f"Held-out: T0 {et_pct['Type0_IntraWave_Elution_pct']:.1f}%, T1 {et_pct['Type1_CrossWave_Coelution_pct']:.1f}%\n"
        f"Repeat 124: T0 {c5b['ext124_locked5wave_type0_pct']:.1f}%, T1 {c5b['ext124_locked5wave_type1_pct']:.1f}%",
        transform=axB.transAxes, ha="right", va="bottom",
        fontsize=5.2, color=MUTED_GRAY, linespacing=1.22,
    )
    axB.set_yticks(yb)
    axB.set_yticklabels(lbls_b, fontsize=5.75)
    axB.set_xlim(0.0, 38.5)
    axB.set_xticks([0, 10, 20, 30])
    axB.set_xlabel("Share of local edge |signed IG| (%)", fontsize=7.0, labelpad=2.0)
    axB.set_title("Local edge attribution (five CD-KWS bands)", fontsize=7.1, pad=5.0, color=CHARCOAL)
    axB.legend(
        loc="lower right", bbox_to_anchor=(0.99, 0.21), frameon=False,
        ncol=1, fontsize=5.55, handlelength=1.0, handletextpad=0.35, labelspacing=0.28,
    )
    style_open_axes(axB)

    # =========================================================================
    # PANEL C: Computational 20-Fold Symmetric Intensity Sweep (0.20x - 4.00x)
    # =========================================================================
    axC = fig.add_subplot(outer[1, 0])
    scales = sw["scales"]
    log_s = np.log2(scales)
    sw_curves = [
        ("SC-PeakChain (Default, Norm)", "SC-PeakChain (Norm)", NAVY, "-o", 1.75, 3.6),
        ("Peak-Ratio P02/P23 (Adaptive)", "Adaptive P02/P23", SLATE, "--s", 1.15, 3.0),
        ("Single-Peak P02 (Adaptive)", "Adaptive P02", BRICK, "-^", 1.35, 3.4),
        ("Single-Peak P02 (Fixed)", "Fixed P02", OCHRE, ":D", 1.25, 2.9),
        ("Peak-Ratio P02/P23 (Fixed)", "Fixed P02/P23", STEEL, "-.v", 1.05, 2.8),
        ("Adaptive 24-Peak LR (Raw)", "Adaptive 24-Peak LR", CHARCOAL, "--x", 1.05, 3.3),
    ]
    axC.axvspan(np.log2(0.20), np.log2(0.55), ymin=0.0, ymax=0.735, color="#F7E4E2", alpha=0.72, zorder=0)
    axC.axvline(0.0, ymin=0.0, ymax=0.735, color="#9AA4AE", ls=":", lw=0.75, zorder=1)

    for mk, lbl, col, sty, lw, ms in sw_curves:
        axC.plot(
            log_s, sw["models"][mk]["bal_acc"], sty, color=col, lw=lw, ms=ms,
            markeredgecolor="white" if "x" not in sty else col,
            markeredgewidth=0.35 if "x" not in sty else 0.9,
            label=lbl, zorder=5 if "SC-Peak" in mk else 4,
        )

    axC.text(
        np.log2(0.32), 0.875, "Dilution\ndrop", ha="center", va="center",
        fontsize=5.2, color=BRICK, fontstyle="italic", linespacing=1.05,
    )
    axC.set_xticks(log_s)
    axC.set_xticklabels([f"{s:.2g}×" for s in scales], fontsize=5.35, rotation=30, ha="right")
    axC.set_xlabel("Computational intensity scale factor", fontsize=7.0, labelpad=2.0)
    axC.set_ylabel("Balanced accuracy (+0.0003 AU noise)", fontsize=6.9, labelpad=2.0)
    axC.set_ylim(0.45, 1.23)
    axC.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    axC.set_title("20-fold intensity sweep (in silico)", fontsize=7.1, pad=5.0, color=CHARCOAL)
    axC.legend(
        loc="upper center", bbox_to_anchor=(0.50, 1.00), frameon=False, ncol=2,
        fontsize=5.2, handlelength=1.35, columnspacing=0.75, handletextpad=0.3, labelspacing=0.18,
    )
    style_open_axes(axC)

    # Shift Panel C left slightly (it only has numeric y-ticks, not long peak names like Panel A!)
    pC = axC.get_position()
    axC.set_position([pC.x0 - 0.055, pC.y0, pC.width + 0.055, pC.height])

    # =========================================================================
    # PANEL D: Computational Marker-Spiking Challenge (Single vs. Dual-View)
    # =========================================================================
    axD = fig.add_subplot(outer[1, 1])
    sc1 = ad["P02_5HMF_Only_Graft"]
    sc2 = ad["Early_Polar_P01P02_Graft"]
    m_ad = [
        ("P02\n(fix.)", "Single_Peak_P02_Fixed"),
        ("P02\n(adap.)", "Single_Peak_P02_Adaptive"),
        ("P02/P23\n(adap.)", "Adaptive_P02_P23_Ratio"),
        ("Dual\nLR22", "DualView_Adaptive_LR22"),
        ("SC-Peak\n(full)", "SC_PeakChain_FullRT_Only"),
        ("SC-Peak\n(dual)", "SC_PeakChain_DualView"),
    ]
    xd = np.arange(len(m_ad))
    wd = 0.25
    fd1 = [sc1[f"{k}_fraud_detected_pct"] / 100.0 for _, k in m_ad]
    fd2 = [sc2[f"{k}_fraud_detected_pct"] / 100.0 for _, k in m_ad]
    ba1 = [sc1["bal_acc_vs_auth_winsum30"][k] for _, k in m_ad]
    auth_pass = [sc1["auth_winsum30_pass_pct"][k] / 100.0 for _, k in m_ad]

    axD.bar(xd - wd, fd1, width=wd, color=BRICK, edgecolor="none", label="P02 graft flagged", zorder=3)
    axD.bar(xd, fd2, width=wd, color=LIGHT_BRICK, edgecolor="none", label="P01+P02 flagged", zorder=3)
    axD.bar(xd + wd, ba1, width=wd, color=NAVY, edgecolor="none", label="BA (P02 vs. auth.)", zorder=3)
    axD.scatter(
        xd + wd, auth_pass, color="white", edgecolor=CHARCOAL, marker="D", s=16, lw=0.85,
        label="Auth. ZGC pass", zorder=6,
    )

    for i in range(len(m_ad)):
        axD.text(
            i - wd - 0.02, fd1[i] + 0.022, f"{fd1[i]*100:.0f}%",
            ha="center", va="bottom", fontsize=4.95,
            fontweight="bold" if (fd1[i] < 0.20 or i == 5) else "normal",
            color=BRICK if fd1[i] < 0.20 else CHARCOAL,
        )
        y_ba_txt = 0.76 if i == 5 else (ba1[i] - 0.045)
        axD.text(
            i + wd, y_ba_txt, f"{ba1[i]:.2f}",
            ha="center", va="top", fontsize=4.85, fontweight="bold", color="white",
        )

    axD.set_xticks(xd)
    axD.set_xticklabels([x[0] for x in m_ad], fontsize=5.55)
    axD.set_ylabel("Flag rate / balanced accuracy", fontsize=6.9, labelpad=2.0)
    axD.set_ylim(0.0, 1.28)
    axD.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    axD.set_title("Marker-spiking challenge (in silico)", fontsize=7.1, pad=5.0, color=CHARCOAL)
    axD.legend(
        loc="upper center", bbox_to_anchor=(0.50, 1.00), frameon=False,
        ncol=2, fontsize=5.3, handlelength=0.95, columnspacing=0.65, handletextpad=0.25, labelspacing=0.22,
    )
    style_open_axes(axD)

    # Shift Panel D left slightly to match Panel C's wider balanced footprint
    pD = axD.get_position()
    axD.set_position([pD.x0 - 0.045, pD.y0, pD.width + 0.045, pD.height])

    # =========================================================================
    # EXACT ALIGNED ACS PANEL LABELS A-D (matching Figs. 1-5)
    # =========================================================================
    fig.text(0.012, 0.976, "A", fontsize=10.5, fontweight="bold", color="#111111", va="top", ha="left")
    fig.text(0.504, 0.976, "B", fontsize=10.5, fontweight="bold", color="#111111", va="top", ha="left")
    fig.text(0.012, 0.488, "C", fontsize=10.5, fontweight="bold", color="#111111", va="top", ha="left")
    fig.text(0.495, 0.488, "D", fontsize=10.5, fontweight="bold", color="#111111", va="top", ha="left")

    png_600 = OUT_DIR / "Fig6_AC_Interpretability_and_Boundaries.png"
    pdf_vec = OUT_DIR / "Fig6_AC_Interpretability_and_Boundaries.pdf"
    png_prv = OUT_DIR / "Fig6_AC_Interpretability_and_Boundaries_preview.png"

    fig.savefig(png_600, dpi=600, facecolor="white")
    fig.savefig(pdf_vec, facecolor="white")
    fig.savefig(png_prv, dpi=250, facecolor="white")
    plt.close(fig)
    print(f"Saved ACS Fig 6:\n  {png_600}\n  {pdf_vec}\n  {png_prv}")


if __name__ == "__main__":
    build_fig6_ac()
