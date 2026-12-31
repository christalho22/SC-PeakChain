# -*- coding: utf-8 -*-
"""
Analytical Chemistry (ACS) House-Style Figure 4 (5-Panel A-E Aligned 1-to-1 with Section 3.4):
Longitudinal Representation Stability, Full-Interval Performance, Per-Sequence Recall,
Mechanistic Decomposition, and Five-Fold Lot-Disjoint Validation across 154 UPLC-PDA Runs.

Strict ACS visual parity with Figures 1-3:
  - 7.4 in double-column width, Arial sans-serif, PDF fonttype 42
  - Restrained Prussian navy (#1B4965), brick (#B83A2D), slate (#8FA6BC), charcoal (#1F1F1F)
  - Row 1: Panel A (3-panel PCA across 154 runs)
  - Row 2: Panel B (All-124 BA horizontal bar chart with P02=1.00 reference) paired row-for-row
           with Panel C (11-sequence recall single-hue Prussian-blue heatmap; zero repeated y-labels!)
  - Row 3: Panel D (Mechanistic decomposition on 124 repeat runs) + Panel E (5-fold lot-disjoint)
"""

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
OUT_DIR = BASE_DIR / "figures" / "ac_style_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Exact shared ACS Analytical Chemistry typography & axis defaults (identical to Figs. 1-3)
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "font.size": 8.0,
    "axes.labelsize": 7.4,
    "axes.titlesize": 7.8,
    "xtick.labelsize": 6.4,
    "ytick.labelsize": 6.4,
    "legend.fontsize": 6.0,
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

# Exact shared restrained ACS palette (identical to Figs. 1-3)
NAVY = "#1B4965"
BRICK = "#B83A2D"
TEAL = "#2A7B6F"
SLATE = "#8FA6BC"
STEEL = "#5C83A3"
CHARCOAL = "#1F1F1F"
MUTED_GRAY = "#5E666E"


def style_open_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)


def build_fig4_ac_5panel():
    lg_v5 = json.loads((RESULTS_DIR / "longitudinal_154_real_results.json").read_text(encoding="utf-8"))
    lg_v6 = json.loads((RESULTS_DIR / "longitudinal_v6_adaptive_norm_results.json").read_text(encoding="utf-8"))
    v7 = json.loads((RESULTS_DIR / "v7_unified_sc_peakchain_results.json").read_text(encoding="utf-8"))
    v8 = json.loads((RESULTS_DIR / "v8_new_analyses.json").read_text(encoding="utf-8"))
    d12 = json.loads((RESULTS_DIR / "real124_node_feature_decomposition.json").read_text(encoding="utf-8"))

    rep = v7["partA_representation_stability_154"]
    sup_rep = v8["part2_supervised_rep_stability"]
    pf_v5 = lg_v5["part2_per_folder_recall_full"]
    pf_v6 = lg_v6["part2_full_rt_window_per_folder"]
    p2_v5 = lg_v5["part2_zero_shot_full"]["All_124_Real"]
    p2_v6 = lg_v6["part2_full_rt_window_n124"]
    ld_full_nrm = lg_v6["part4_lot_disjoint_cross_date"]["full_norm"]
    ld_full_raw = lg_v6["part4_lot_disjoint_cross_date"]["full_raw"]

    ba_a = d12["blockA_adaptive_table_classifiers"]["Full_RT_24Peak"]
    bb_n = d12["blockB_node_feature_ablation"]["Full_RT_Norm"]
    bb_r = d12["blockB_node_feature_ablation"]["Full_RT_Raw"]
    bc_n = d12["blockC_pooling_ablation"]["Full_RT_Norm"]
    bc_r = d12["blockC_pooling_ablation"]["Full_RT_Raw"]

    fig = plt.figure(figsize=(7.4, 7.85))
    outer = gridspec.GridSpec(
        3, 1, figure=fig,
        left=0.072, right=0.968, top=0.942, bottom=0.062,
        hspace=0.46,
        height_ratios=[0.95, 1.08, 0.96],
    )

    # =========================================================================
    # PANEL A: 3-Panel Representation Stability PCA (All 154 Real Runs)
    # =========================================================================
    gs_A = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0], wspace=0.26)
    y154 = np.array(rep["meta_all154"]["y"])
    ep154 = np.array(rep["meta_all154"]["epoch_group"])
    ep_markers = {
        "Spring_Train": ("o", 17, 0.72),
        "Winter": ("^", 19, 0.86),
        "Conc_2.4x": ("s", 20, 0.96),
        "Apr16": ("D", 15, 0.84),
        "Summer": ("v", 19, 0.86),
    }
    pca_specs = [
        ("Raw 309-ch 3D matrix", rep["Full_309ch_3D_FixedGrid"], MUTED_GRAY, None),
        ("Supervised RT-aligned 1D-CNN", sup_rep["Supervised_RTAligned_1DCNN"], MUTED_GRAY,
         f"Supervised 5-λ PLS-DA: class {sup_rep['Supervised_PLSDA_5Wave']['sil_chem_ext124']:+.3f}, "
         f"epoch {sup_rep['Supervised_PLSDA_5Wave']['sil_tech_zgc_epochs']:+.3f}"),
        ("Supervised SC-PeakChain", rep["SC_PeakChain_Default_Norm"], NAVY, None),
    ]

    for idx_p, (pttl, rdict, mcol, foot_txt) in enumerate(pca_specs):
        ax = fig.add_subplot(gs_A[idx_p])
        coords = np.array(rdict["pca2_coords_all154"])
        vp = rdict["pca2_var_pct"]
        for ep_k, (mk, sz, al) in ep_markers.items():
            for cls_v, col in [(0, NAVY), (1, BRICK)]:
                m = (ep154 == ep_k) & (y154 == cls_v)
                if not m.any():
                    continue
                ax.scatter(
                    coords[m, 0], coords[m, 1], c=col, marker=mk, s=sz, alpha=al,
                    edgecolor="#111111" if ep_k == "Conc_2.4x" else "white",
                    linewidths=0.65 if ep_k == "Conc_2.4x" else 0.30,
                    zorder=4 if ep_k == "Conc_2.4x" else 3,
                )
        cs = rdict["sil_chem_ext124"]
        ts = rdict["sil_tech_zgc_epochs"]
        gp = rdict["cos_separation_gap"]
        ax.set_title(pttl, fontsize=7.4, pad=4.0, color=NAVY if idx_p == 2 else CHARCOAL,
                     fontweight="bold" if idx_p == 2 else "normal")
        ax.text(
            0.50, 0.97,
            f"Class Sil {cs:+.3f} | Epoch Sil {ts:+.3f}\nCosine gap {gp:+.3f}",
            transform=ax.transAxes, ha="center", va="top",
            fontsize=5.75, color=mcol, linespacing=1.18,
        )
        if foot_txt:
            ax.text(
                0.50, 0.03, foot_txt,
                transform=ax.transAxes, ha="center", va="bottom",
                fontsize=5.1, color=MUTED_GRAY,
            )
        ax.set_xlabel(f"PC1 ({vp[0]:.1f}%)", fontsize=6.9, labelpad=1.8)
        ax.set_ylabel(f"PC2 ({vp[1]:.1f}%)", fontsize=6.9 if idx_p == 0 else 6.5,
                      labelpad=1.8 if idx_p == 0 else 1.2)
        ax.tick_params(labelsize=5.9)
        ymin, ymax = ax.get_ylim()
        span_y = ymax - ymin
        pad_b = 0.14 * span_y if foot_txt else 0.05 * span_y
        ax.set_ylim(ymin - pad_b, ymax + 0.30 * span_y)
        style_open_axes(ax)

        if idx_p == 1:
            leg_a = [
                Line2D([0], [0], marker="o", color="w", markerfacecolor=NAVY, ms=4.8, label="GC"),
                Line2D([0], [0], marker="o", color="w", markerfacecolor=BRICK, ms=4.8, label="ZGC"),
                Line2D([0], [0], marker="o", color="w", markerfacecolor="#555555", ms=4.4, label="Spring ref. (30)"),
                Line2D([0], [0], marker="^", color="w", markerfacecolor="#555555", ms=4.8, label="Winter (60)"),
                Line2D([0], [0], marker="s", color="w", markerfacecolor="#555555", markeredgecolor="#111111", ms=4.6, label="Conc. ZGC (18)"),
                Line2D([0], [0], marker="D", color="w", markerfacecolor="#555555", ms=4.2, label="April (16)"),
                Line2D([0], [0], marker="v", color="w", markerfacecolor="#555555", ms=4.8, label="Summer (30)"),
            ]
            ax.legend(
                handles=leg_a, loc="upper center", bbox_to_anchor=(0.48, -0.20),
                frameon=False, ncol=7, fontsize=5.75, columnspacing=0.72, handletextpad=0.22,
            )

    # =========================================================================
    # ROW 2: PANEL B (All-124 BA Horizontal Bars) + PANEL C (11-Sequence Recall Heatmap)
    # Row-for-row aligned across all 8 methods — ZERO repeated y-axis labels!
    # =========================================================================
    ext_folders = [
        ("ZGC(2021.12.26)", "Dec 26\nZ(7)"),
        ("ZGC(2021.12.27)", "Dec 27\nZ(8)"),
        ("ZGC(2022.1.3)", "Jan 3\nZ(15)"),
        ("GC(2022.1.9)", "Jan 9\nG(15)"),
        ("ZGC(2022.1.14)", "Jan 14\nZ(15)"),
        ("ZGC(2022.3.23)", "Mar 23*\nZ(13)"),
        ("ZGC(2022.3.30)", "Mar 30*\nZ(5)"),
        ("ZGC(2022.4.12)", "Apr 12†\nZ(1)"),
        ("ZGZ(2022.04.16)", "Apr 16\nZ(15)"),
        ("GC(2022.6.21)", "Jun 21\nG(15)"),
        ("ZGC(2022.6.21)", "Jun 21\nZ(15)"),
    ]
    hm_specs = [
        ("PLS-DA (5-λ)", "v5", "PLS-DA (CD-KWS 5-Wave)"),
        ("2D-CNN", "v5", "2D-CNN (DAD Map)"),
        ("1D-CNN (RT-aligned)", "v5", "1D-CNN (RT-Aligned)"),
        ("24-Peak LR (fixed)", "v5", "24-Peak Area + LR"),
        ("P02/P23 (fixed)", "v5", "Peak-Ratio P02/P23"),
        ("Adaptive 24-Peak LR", "v6", "Adaptive 24-Peak LR"),
        ("Edge-free set (Norm)", "v6", "NodeOnly_50k (Norm)"),
        ("SC-PeakChain (Norm)", "v6", "LocalGNN_T01_50k (Norm)"),
    ]
    n_m = len(hm_specs)
    ba_vals = np.array([
        float(p2_v5[mkey]["ens_bal_acc"] if src == "v5" else p2_v6[mkey]["All_124"]["ens_bal_acc"])
        for _, src, mkey in hm_specs
    ])
    mat_c = np.zeros((n_m, len(ext_folders)), dtype=float)
    for i, (_, src, mkey) in enumerate(hm_specs):
        for j, (fk, _) in enumerate(ext_folders):
            vc = pf_v5[mkey][fk] if src == "v5" else pf_v6[mkey][fk]
            mat_c[i, j] = float(vc["recall"]) if isinstance(vc, dict) else float(vc)

    # Exact manual horizontal layout for Row 2 inside outer[1]'s vertical bounds
    row2_box = outer[1].get_position(fig)
    y2_bot, y2_h = row2_box.y0, row2_box.height

    x_b0, w_b = 0.162, 0.195
    x_c0, w_c = 0.392, 0.512
    x_cb0, w_cb = 0.916, 0.013

    axB = fig.add_axes([x_b0, y2_bot, w_b, y2_h])
    axC = fig.add_axes([x_c0, y2_bot, w_c, y2_h])
    axC_cb = fig.add_axes([x_cb0, y2_bot, w_cb, y2_h])

    # Panel B: Horizontal BA bars aligned row-for-row with Panel C (top=row 0, bottom=row 7)
    y_idx = np.arange(n_m)
    bar_cols = [SLATE] * 5 + [STEEL, NAVY, NAVY]
    axB.axvline(1.00, color=BRICK, ls="--", lw=0.80, alpha=0.85, zorder=1)
    axB.text(1.00, -0.62, "P02 (1.00)", ha="center", va="bottom", fontsize=5.4, color=BRICK)
    axB.barh(y_idx, ba_vals, height=0.62, color=bar_cols, edgecolor="none", zorder=3)
    axB.axhline(5.5, color="#C8D0D8", ls=":", lw=0.75, zorder=2)

    for i, vb in enumerate(ba_vals):
        x_txt = 1.038 if vb >= 0.95 else vb + 0.025
        axB.text(
            x_txt, i, f"{vb:.3f}", ha="left", va="center",
            fontsize=5.5,
            fontweight="bold" if i >= 6 else "normal",
            color=NAVY if i >= 6 else CHARCOAL,
            bbox=dict(fc="white", ec="none", pad=0.25, alpha=0.92) if 0.80 <= vb < 0.95 else None,
            zorder=5,
        )

    axB.set_ylim(n_m - 0.5, -0.5)
    axB.set_xlim(0.0, 1.30)
    axB.set_xticks([0.0, 0.5, 1.0])
    axB.set_xticklabels(["0.0", "0.5", "1.0"], fontsize=6.0)
    axB.set_xlabel("Balanced accuracy (n = 124)", fontsize=6.8, labelpad=2.2)
    axB.set_yticks(y_idx)
    axB.set_yticklabels([x[0] for x in hm_specs], fontsize=6.2)
    axB.get_yticklabels()[-1].set_fontweight("bold")
    axB.get_yticklabels()[-1].set_color(NAVY)
    axB.tick_params(axis="y", length=2.0, pad=2.2)
    axB.tick_params(axis="x", length=2.0, pad=1.8)
    style_open_axes(axB)

    # Panel C: Single-hue ACS Prussian-blue recall heatmap across all 11 repeat sequences
    cmap_navy = LinearSegmentedColormap.from_list(
        "acs_recall", ["#F3F6FA", "#D3E2EE", "#8AB2D0", "#3D77A3", "#1B4965"]
    )
    imC = axC.imshow(mat_c, cmap=cmap_navy, vmin=0.0, vmax=1.0, aspect="auto", interpolation="nearest")

    axC.set_xticks(np.arange(-0.5, len(ext_folders), 1), minor=True)
    axC.set_yticks(np.arange(-0.5, n_m, 1), minor=True)
    axC.grid(which="minor", color="white", linestyle="-", linewidth=0.7)
    axC.tick_params(which="minor", bottom=False, left=False)
    axC.axhline(5.5, color="#FFFFFF", lw=1.9, zorder=4)

    # Subtle brick box around the 2 concentrated ZGC columns (Mar 23*, Mar 30*)
    rect_conc = Rectangle(
        (4.5, -0.5), 2.0, n_m,
        fill=False, edgecolor=BRICK, linewidth=1.1, zorder=6, clip_on=False,
    )
    axC.add_patch(rect_conc)
    axC.text(2.0, -0.62, "Winter (n = 60, Grid A)", ha="center", va="bottom", fontsize=5.5, color=MUTED_GRAY)
    axC.text(5.5, -0.62, "Conc. ZGC (18)", ha="center", va="bottom", fontsize=5.5, color=BRICK)
    axC.text(9.5, -0.62, "Summer (30)", ha="center", va="bottom", fontsize=5.5, color=MUTED_GRAY)

    for i in range(n_m):
        for j in range(len(ext_folders)):
            v = mat_c[i, j]
            txt_col = "white" if v >= 0.58 else (BRICK if v <= 0.10 else CHARCOAL)
            axC.text(
                j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.25,
                fontweight="bold" if (i == n_m - 1 or v <= 0.10) else "normal",
                color=txt_col,
            )

    axC.set_xticks(np.arange(len(ext_folders)))
    axC.set_xticklabels([x[1] for x in ext_folders], fontsize=5.2)
    axC.set_yticks(y_idx)
    axC.set_yticklabels([])
    axC.tick_params(axis="x", length=2.0, pad=1.6)
    axC.tick_params(axis="y", length=0)
    for sp in axC.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.65)
        sp.set_color("#333333")

    cbC = fig.colorbar(imC, cax=axC_cb)
    cbC.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
    cbC.set_ticklabels(["0.0", "0.25", "0.5", "0.75", "1.0"])
    cbC.ax.tick_params(labelsize=5.5, length=2.0, width=0.55, pad=1.5)
    cbC.outline.set_linewidth(0.55)
    cbC.set_label("Per-sequence recall", fontsize=6.4, labelpad=2.5)

    # =========================================================================
    # ROW 3: PANEL D (Mechanistic Decomposition) | PANEL E (5-Fold Lot-Disjoint)
    # =========================================================================
    gs_Bot = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=outer[2], width_ratios=[1.52, 0.84], wspace=0.24
    )

    # Panel D: Mechanistic Decomposition on 124 Repeat Runs
    axD = fig.add_subplot(gs_Bot[0])
    decomp_specs = [
        ("Adap.\nLR", ba_a["Adap_Table + LR-L2 (Norm)"]["BalAcc"], ba_a["Adap_Table + LR-L2 (Raw)"]["BalAcc"]),
        ("Adap.\nMLP", ba_a["Adap_Table + MLP-50k (Norm)"]["BalAcc"], ba_a["Adap_Table + MLP-50k (Raw)"]["BalAcc"]),
        ("Mean\npool", bc_n["mean_only"]["BalAcc"], bc_r["mean_only"]["BalAcc"]),
        ("[RT,λ,\nh,a]", bb_n["NodeOnly_50k"]["PeakTable_Info_Only [RT,λ,h,a]"]["BalAcc"],
         bb_r["NodeOnly_50k"]["PeakTable_Info_Only [RT,λ,h,a]"]["BalAcc"]),
        ("w/o\nUV", bb_n["NodeOnly_50k"]["wo_PeakApex_UV (drop 7..11)"]["BalAcc"],
         bb_r["NodeOnly_50k"]["wo_PeakApex_UV (drop 7..11)"]["BalAcc"]),
        ("w/o\nshape", bb_n["NodeOnly_50k"]["wo_Peak_Shape (drop FWHM,Asym)"]["BalAcc"],
         bb_r["NodeOnly_50k"]["wo_Peak_Shape (drop FWHM,Asym)"]["BalAcc"]),
        ("5-λ UV\nonly", bb_n["NodeOnly_50k"]["UV_Only [5D UV unit vec]"]["BalAcc"],
         bb_r["NodeOnly_50k"]["UV_Only [5D UV unit vec]"]["BalAcc"]),
        ("SC-Peak\nChain", bb_n["LocalGNN_T01_50k"]["Full_12D_Baseline"]["BalAcc"],
         bb_r["LocalGNN_T01_50k"]["Full_12D_Baseline"]["BalAcc"]),
    ]
    xd = np.arange(len(decomp_specs))
    wd = 0.35
    v_nrm = [d[1] for d in decomp_specs]
    v_raw = [d[2] for d in decomp_specs]

    axD.axhline(0.9734, color="#C8D0D8", ls="--", lw=0.65, zorder=0)
    axD.bar(xd - wd / 2, v_nrm, width=wd, color=NAVY, edgecolor="none", label="Norm", zorder=3)
    axD.bar(xd + wd / 2, v_raw, width=wd, color=SLATE, edgecolor="none", label="Raw", zorder=3)

    for i, (vn, vr) in enumerate(zip(v_nrm, v_raw)):
        axD.text(
            i - wd / 2 - 0.02, vn + 0.018, f"{vn:.2f}", ha="center", va="bottom",
            fontsize=5.2, color=BRICK if vn < 0.75 else (NAVY if i >= 5 else CHARCOAL),
            fontweight="bold" if (i >= 6 or vn < 0.75) else "normal",
        )
        axD.text(
            i + wd / 2 + 0.02, vr + 0.018, f"{vr:.2f}", ha="center", va="bottom",
            fontsize=5.2, color=BRICK if vr < 0.75 else MUTED_GRAY,
            fontweight="bold" if i >= 6 else "normal",
        )

    axD.axvline(1.5, color="#B8BFC7", ls=":", lw=0.75, zorder=1)
    axD.axvline(4.5, color="#B8BFC7", ls=":", lw=0.75, zorder=1)
    axD.text(0.5, 1.135, "Adaptive table\n(MLP = 0 gain)", ha="center", va="center",
             fontsize=5.45, color=MUTED_GRAY, linespacing=1.08)
    axD.text(3.0, 1.135, "Pooling / UV\nablated", ha="center", va="center",
             fontsize=5.45, color=BRICK, linespacing=1.08)
    axD.text(6.0, 1.135, "Peak-apex UV +\nselective pooling", ha="center", va="center",
             fontsize=5.45, color=NAVY, fontweight="bold", linespacing=1.08)

    axD.set_xticks(xd)
    axD.set_xticklabels([d[0] for d in decomp_specs], fontsize=5.8)
    axD.set_ylabel("Balanced accuracy (n = 124)", fontsize=7.0)
    axD.set_ylim(0.0, 1.26)
    axD.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    axD.legend(
        loc="upper right", bbox_to_anchor=(1.0, 1.13), frameon=False,
        ncol=2, fontsize=5.8, handlelength=1.1, columnspacing=0.7, handletextpad=0.3,
    )
    style_open_axes(axD)

    # Panel E: 5-Fold Lot-Disjoint Cross-Date Validation (Full Interval)
    axE = fig.add_subplot(gs_Bot[1])
    ld_specs = [
        ("Adap. LR\n(Norm)", ld_full_nrm["Adaptive 24-Peak LR (Norm)"]),
        ("Adap. LR\n(Raw)", ld_full_raw["Adaptive 24-Peak LR"]),
        ("No-MP\nedges", ld_full_nrm["NodeEdge_50k (Norm)"]),
        ("Edge-free\nset", ld_full_nrm["NodeOnly_50k (Norm)"]),
        ("SC-Peak\nChain", ld_full_nrm["LocalGNN_T01_50k (Norm)"]),
    ]
    xe = np.arange(len(ld_specs))
    we = 0.36
    ld_ba = [s[1]["All_124"]["ens_bal_acc"] for s in ld_specs]
    ld_c18 = [s[1]["Conc18"]["ens_acc"] for s in ld_specs]

    axE.bar(xe - we / 2, ld_ba, width=we, color=NAVY, edgecolor="none", label="Lot-disjoint BA", zorder=3)
    axE.bar(xe + we / 2, ld_c18, width=we, color=BRICK, edgecolor="none", alpha=0.88, label="Conc. ZGC recall", zorder=3)

    for i, (vb, vc) in enumerate(zip(ld_ba, ld_c18)):
        axE.text(
            i - we / 2 - 0.04, vb + 0.018, f"{vb:.2f}", ha="center", va="bottom",
            fontsize=5.15, color=NAVY if i >= 3 else CHARCOAL,
            fontweight="bold" if i == 4 else "normal",
        )
        axE.text(
            i + we / 2 + 0.04, vc + 0.018, f"{vc:.2f}", ha="center", va="bottom",
            fontsize=5.15, color=BRICK if vc < 0.20 else MUTED_GRAY,
            fontweight="bold" if vc < 0.20 else "normal",
        )

    axE.axvline(1.5, color="#B8BFC7", ls=":", lw=0.75, zorder=1)
    axE.text(3.0, 1.135, "Peak-centric (Norm)", ha="center", va="center",
             fontsize=5.5, color=NAVY)
    axE.set_xticks(xe)
    axE.set_xticklabels([s[0] for s in ld_specs], fontsize=5.8)
    axE.set_ylabel("Unseen-lot score", fontsize=7.0)
    axE.set_ylim(0.0, 1.26)
    axE.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    axE.legend(
        loc="upper right", bbox_to_anchor=(1.02, 1.13), frameon=False,
        ncol=2, fontsize=5.65, handlelength=1.0, columnspacing=0.55, handletextpad=0.25,
    )
    style_open_axes(axE)

    # =========================================================================
    # EXACT ALIGNED ACS PANEL LABELS A-E (matching Figs. 1-3)
    # =========================================================================
    fig.text(0.012, 0.976, "A", fontsize=10.5, fontweight="bold", color="#111111", va="top", ha="left")
    fig.text(0.012, 0.634, "B", fontsize=10.5, fontweight="bold", color="#111111", va="top", ha="left")
    fig.text(0.370, 0.634, "C", fontsize=10.5, fontweight="bold", color="#111111", va="top", ha="left")
    fig.text(0.012, 0.310, "D", fontsize=10.5, fontweight="bold", color="#111111", va="top", ha="left")
    fig.text(0.625, 0.310, "E", fontsize=10.5, fontweight="bold", color="#111111", va="top", ha="left")

    png_600 = OUT_DIR / "Fig4_AC_Longitudinal_Robustness.png"
    pdf_vec = OUT_DIR / "Fig4_AC_Longitudinal_Robustness.pdf"
    png_prv = OUT_DIR / "Fig4_AC_Longitudinal_Robustness_preview.png"

    fig.savefig(png_600, dpi=600, facecolor="white")
    fig.savefig(pdf_vec, facecolor="white")
    fig.savefig(png_prv, dpi=250, facecolor="white")
    plt.close(fig)
    print(f"Saved 5-panel ACS Fig 4:\n  {png_600}\n  {pdf_vec}\n  {png_prv}")


if __name__ == "__main__":
    build_fig4_ac_5panel()
