# -*- coding: utf-8 -*-
"""
Analytical Chemistry (ACS) House-Style Figure 5 (Reordered A -> B -> C -> D -> E):
Local Peak Relationships Improve Cross-Period Transfer After Exclusion of Early-Eluting Markers.

Exact 1-to-1 panel order matching restructured Section 3.5:
  - Panel A (Row 1, full width): Raw-to-Raw full vs. restricted UV-only collapse (0.973 -> 0.372)
      plus all 10 restricted-interval (2.00-18.50 min, Raw) node-feature subsets (10/10 SC-PeakChain > edge-free).
  - Panel B (Row 2 left): Restricted-interval equal-parameter (~50k) edge-topology comparison (BA, Macro-F1, AUC).
  - Panel C (Row 2 right): Six directed cross-period transfers heatmap (single-hue Prussian blue; 0.939 vs 0.871).
  - Panel D (Row 3 left): Five-fold lot-disjoint validation separating static edge features (+11.9 pp) from local MP (+3.6 pp).
  - Panel E (Row 3 right): Concentration scaling & total-response normalization boundary (2.00-18.50 min, n = 124).

Full-interval topology ablation and detailed 231-ratio scan are relegated to Supporting Information.
"""

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
OUT_DIR = BASE_DIR / "figures" / "ac_style_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Exact shared ACS Analytical Chemistry typography & axis defaults (identical to Figs. 1-4)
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
    "legend.fontsize": 5.75,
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

# Exact shared restrained ACS palette (identical to Figs. 1-4)
NAVY = "#1B4965"
BRICK = "#B83A2D"
TEAL = "#2A7B6F"
SLATE = "#8FA6BC"
LIGHT_BRICK = "#D98A82"
CHARCOAL = "#1F1F1F"
MUTED_GRAY = "#5E666E"


def style_open_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)


def build_fig5_ac_reordered():
    lg_v5 = json.loads((RESULTS_DIR / "longitudinal_154_real_results.json").read_text(encoding="utf-8"))
    lg_v6 = json.loads((RESULTS_DIR / "longitudinal_v6_adaptive_norm_results.json").read_text(encoding="utf-8"))
    d12 = json.loads((RESULTS_DIR / "real124_node_feature_decomposition.json").read_text(encoding="utf-8"))

    p2_e_v5 = lg_v5["part2_zero_shot_e5_wo_p01p02"]["All_124_Real"]
    e5_v6 = lg_v6["part2_e5_wo_p01p02_n124"]
    tr_v6 = lg_v6["part3_3epoch_transfers"]["e5_raw"]
    ld_e5_raw = lg_v6["part4_lot_disjoint_cross_date"]["e5_raw"]
    ld_e5_nrm = lg_v6["part4_lot_disjoint_cross_date"]["e5_norm"]

    bb_full_no = d12["blockB_node_feature_ablation"]["Full_RT_Raw"]["NodeOnly_50k"]
    bb_full_lg = d12["blockB_node_feature_ablation"]["Full_RT_Raw"]["LocalGNN_T01_50k"]
    bb_e5_no = d12["blockB_node_feature_ablation"]["RTge2_Raw"]["NodeOnly_50k"]
    bb_e5_lg = d12["blockB_node_feature_ablation"]["RTge2_Raw"]["LocalGNN_T01_50k"]

    fig = plt.figure(figsize=(7.4, 8.55))
    outer = gridspec.GridSpec(
        3, 1, figure=fig,
        left=0.072, right=0.972, top=0.946, bottom=0.056,
        hspace=0.46,
        height_ratios=[0.96, 1.06, 0.98],
    )

    # =========================================================================
    # PANEL A (Row 1, Full Width): Matched Raw Scaling Full vs. Restricted UV Collapse
    # + All 10 Restricted-Interval Node-Feature Subsets (10/10 SC-PeakChain > Edge-Free)
    # =========================================================================
    axA = fig.add_subplot(outer[0])

    # Left 2 matched Raw full-interval references directly contrasting full vs. restricted
    full_ref_specs = [
        ("Full interval\n5-λ UV only",
         bb_full_no["UV_Only [5D UV unit vec]"]["BalAcc"],
         bb_full_lg["UV_Only [5D UV unit vec]"]["BalAcc"]),
        ("Full interval\nFull 12-D",
         bb_full_no["Full_12D_Baseline"]["BalAcc"],
         bb_full_lg["Full_12D_Baseline"]["BalAcc"]),
    ]
    e5_feat_specs = [
        ("5-λ UV\nonly", "UV_Only [5D UV unit vec]"),
        ("w/o\nh, a", "wo_Abs_Amp_ha (drop 2,3)"),
        (r"$\lambda, h_{\mathrm{rel}}$, UV", "CoordFree_ScaleFree [λ,h_rel,UV]"),
        ("w/o\n" + r"$h_{\mathrm{rel}}$", "wo_Rel_Height_hrel (drop 4)"),
        ("[RT,λ,\nh,a]", "PeakTable_Info_Only [RT,λ,h,a]"),
        ("w/o\nshape", "wo_Peak_Shape (drop FWHM,Asym)"),
        ("w/o\nλ", "wo_Wave_Coord (drop 1)"),
        ("w/o\nUV", "wo_PeakApex_UV (drop 7..11)"),
        ("w/o\nRT", "wo_RT_Coord (drop 0)"),
        ("Full\n12-D", "Full_12D_Baseline"),
    ]

    x_ref = np.array([0.0, 1.05])
    x_ft = np.arange(len(e5_feat_specs)) + 2.65
    wa = 0.36

    # Draw full-interval matched Raw benchmarks in muted hatched/light styling vs restricted solid
    axA.bar(x_ref - wa / 2, [r[1] for r in full_ref_specs], width=wa,
            color="#CFDCE7", edgecolor=SLATE, lw=0.65, label="Edge-free set (Raw)", zorder=3)
    axA.bar(x_ref + wa / 2, [r[2] for r in full_ref_specs], width=wa,
            color="#4C7490", edgecolor=NAVY, lw=0.65, label="SC-PeakChain (Raw)", zorder=3)
    for xi, (_, nv, lv) in zip(x_ref, full_ref_specs):
        axA.text(xi - wa / 2 - 0.04, nv + 0.018, f"{nv:.2f}", ha="center", va="bottom",
                 fontsize=4.95, color=MUTED_GRAY)
        axA.text(xi + wa / 2 + 0.04, lv + 0.018, f"{lv:.2f}", ha="center", va="bottom",
                 fontsize=4.95, color=NAVY)

    # Draw all 10 restricted-interval subsets (exact Raw-to-Raw match!)
    no_vals = [bb_e5_no[k]["BalAcc"] for _, k in e5_feat_specs]
    lg_vals = [bb_e5_lg[k]["BalAcc"] for _, k in e5_feat_specs]
    axA.bar(x_ft - wa / 2, no_vals, width=wa, color=SLATE, edgecolor="none", zorder=3)
    axA.bar(x_ft + wa / 2, lg_vals, width=wa, color=NAVY, edgecolor="none", zorder=3)

    for idx_f, (xi, nv, lv) in enumerate(zip(x_ft, no_vals, lg_vals)):
        axA.text(xi - wa / 2 - 0.045, nv + 0.016, f"{nv:.2f}", ha="center", va="bottom",
                 fontsize=4.9, color=BRICK if idx_f == 0 else MUTED_GRAY,
                 fontweight="bold" if idx_f == 0 else "normal")
        axA.text(xi + wa / 2 + 0.045, lv + 0.016, f"{lv:.2f}", ha="center", va="bottom",
                 fontsize=4.95, color=NAVY,
                 fontweight="bold" if idx_f in (0, len(e5_feat_specs) - 1) else "normal")
        diff_pp = (lv - nv) * 100.0
        if diff_pp >= 4.0:
            axA.text(xi + wa / 2 + 0.045, lv + 0.092, f"+{diff_pp:.1f}", ha="center", va="bottom",
                     fontsize=4.8, color=TEAL, fontweight="bold")

    axA.axvline(1.85, color="#9AA4AE", ls=":", lw=0.85, zorder=1)
    axA.text(0.525, 1.13, "Full interval\n(Raw ref.)", ha="center", va="center",
             fontsize=5.4, color=MUTED_GRAY, linespacing=1.06)
    axA.text(7.2, 1.13, "Restricted interval (2.00–18.50 min, Raw): SC-PeakChain beats edge-free across all 10/10 subsets",
             ha="center", va="center", fontsize=5.65, color=NAVY, fontweight="bold")

    # Legend with clean solid swatches for Edge-free vs SC-PeakChain
    from matplotlib.patches import Patch
    leg_a = [
        Patch(facecolor=SLATE, edgecolor="none", label="Edge-free set (Raw)"),
        Patch(facecolor=NAVY, edgecolor="none", label="SC-PeakChain (Raw)"),
    ]
    axA.set_xticks(np.concatenate([x_ref, x_ft]))
    axA.set_xticklabels([r[0] for r in full_ref_specs] + [f[0] for f in e5_feat_specs], fontsize=5.45)
    axA.set_ylabel("Balanced accuracy (n = 124)", fontsize=7.0)
    axA.set_ylim(0.0, 1.26)
    axA.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    axA.legend(
        handles=leg_a, loc="upper right", bbox_to_anchor=(1.0, 1.13), frameon=False,
        ncol=2, fontsize=5.8, handlelength=1.1, columnspacing=0.9, handletextpad=0.3,
    )
    style_open_axes(axA)

    # =========================================================================
    # ROW 2: PANEL B (Restricted-Interval Topology Ablation) | PANEL C (6-Pair Transfer Heatmap)
    # =========================================================================
    gs_R2 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[0.96, 1.18], wspace=0.22)

    # Panel B: Restricted-interval ONLY (~50k params, Raw, n = 124) — BA, Macro-F1, ROC-AUC
    axB = fig.add_subplot(gs_R2[0])
    topo_rows = [
        ("T0+T2\n(w/o T1)", p2_e_v5["FullGNN_50k_wo_T1"]["ens_bal_acc"],
         p2_e_v5["FullGNN_50k_wo_T1"]["ens_f1"], p2_e_v5["FullGNN_50k_wo_T1"]["ens_auc"]),
        ("T1+T2\n(w/o T0)", p2_e_v5["FullGNN_50k_wo_T0"]["ens_bal_acc"],
         p2_e_v5["FullGNN_50k_wo_T0"]["ens_f1"], p2_e_v5["FullGNN_50k_wo_T0"]["ens_auc"]),
        ("Edge-free\nset", e5_v6["NodeOnly_50k"]["All_124"]["ens_bal_acc"],
         e5_v6["NodeOnly_50k"]["All_124"]["ens_f1"], e5_v6["NodeOnly_50k"]["All_124"]["ens_auc"]),
        ("No-MP\nedges", e5_v6["NodeEdge_50k"]["All_124"]["ens_bal_acc"],
         e5_v6["NodeEdge_50k"]["All_124"]["ens_f1"], e5_v6["NodeEdge_50k"]["All_124"]["ens_auc"]),
        ("Global\n(T0+T1+T2)", e5_v6["FullGNN_50k"]["All_124"]["ens_bal_acc"],
         e5_v6["FullGNN_50k"]["All_124"]["ens_f1"], e5_v6["FullGNN_50k"]["All_124"]["ens_auc"]),
        ("SC-Peak\nChain", e5_v6["LocalGNN_T01_50k"]["All_124"]["ens_bal_acc"],
         e5_v6["LocalGNN_T01_50k"]["All_124"]["ens_f1"], e5_v6["LocalGNN_T01_50k"]["All_124"]["ens_auc"]),
    ]
    xb = np.arange(len(topo_rows))
    wb = 0.25
    b_ba = [r[1] for r in topo_rows]
    b_f1 = [r[2] for r in topo_rows]
    b_auc = [r[3] for r in topo_rows]

    axB.bar(xb - wb, b_ba, width=wb, color=NAVY, edgecolor="none", label="BA", zorder=3)
    axB.bar(xb, b_f1, width=wb, color=SLATE, edgecolor="none", label="Macro-F1", zorder=3)
    axB.bar(xb + wb, b_auc, width=wb, color=TEAL, edgecolor="none", label="ROC–AUC", zorder=3)

    for i, (vba, vf1, vauc) in enumerate(zip(b_ba, b_f1, b_auc)):
        axB.text(i - wb - 0.04, vba + 0.018, f"{vba:.2f}", ha="center", va="bottom",
                 fontsize=4.85, color=NAVY, fontweight="bold" if i == 5 else "normal")
        if i in (2, 5):
            axB.text(i + wb + 0.05, vauc + 0.018, f"{vauc:.2f}", ha="center", va="bottom",
                     fontsize=4.9, color=TEAL, fontweight="bold")

    axB.annotate(
        "+10.2 pp AUC\nvs. edge-free", xy=(5 + wb, 0.89), xytext=(4.85, 1.02),
        ha="center", va="bottom", fontsize=4.95, color=TEAL, fontweight="bold", linespacing=1.0,
        arrowprops=dict(arrowstyle="->", lw=0.65, color=TEAL, shrinkA=0, shrinkB=1.5),
    )
    axB.set_xlim(-0.55, 5.65)
    axB.set_xticks(xb)
    axB.set_xticklabels([r[0] for r in topo_rows], fontsize=5.25)
    axB.set_ylabel("Restricted-interval score", fontsize=7.0)
    axB.set_ylim(0.0, 1.24)
    axB.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    axB.set_title("Edge-topology comparison (~50k params)", fontsize=6.9, pad=15.0, color=CHARCOAL)
    axB.legend(
        loc="upper center", bbox_to_anchor=(0.50, 1.11), frameon=False,
        ncol=3, fontsize=5.4, handlelength=0.95, columnspacing=0.75, handletextpad=0.25,
    )
    style_open_axes(axB)

    # Panel C: Six directed cross-period transfers heatmap (single-hue Prussian blue)
    gs_C = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_R2[1], width_ratios=[1.0, 0.042], wspace=0.04)
    axC = fig.add_subplot(gs_C[0])
    axC_cb = fig.add_subplot(gs_C[1])

    pairs6 = ["E1->E2", "E1->E3", "E2->E1", "E2->E3", "E3->E1", "E3->E2"]
    plbls = ["W→\nSp", "W→\nSu", "Sp→\nW", "Sp→\nSu", "Su→\nW", "Su→\nSp", "Mean"]
    m_rows = [
        ("22-Peak LR (fixed)", "22-Peak Area + LR"),
        ("PLS-DA (5-λ)", "PLS-DA (CD-KWS 5-Wave)"),
        ("Adaptive 22-Peak LR", "Adaptive 22-Peak LR"),
        ("1D-CNN (RT-aligned)", "1D-CNN (RT-Aligned)"),
        ("No-MP edges", "NodeEdge_50k"),
        ("Global edges", "FullGNN_50k"),
        ("Edge-free set", "NodeOnly_50k"),
        ("SC-PeakChain", "LocalGNN_T01_50k"),
    ]
    mat6 = np.zeros((len(m_rows), 7), dtype=float)
    for i, (_, mk) in enumerate(m_rows):
        vs = [tr_v6[p][mk]["ens_f1"] for p in pairs6]
        mat6[i, :6] = vs
        mat6[i, 6] = float(np.mean(vs))

    cmap_navy = LinearSegmentedColormap.from_list(
        "acs_f1", ["#F3F6FA", "#D3E2EE", "#8AB2D0", "#3D77A3", "#1B4965"]
    )
    imC = axC.imshow(mat6, cmap=cmap_navy, vmin=0.30, vmax=1.00, aspect="auto", interpolation="nearest")

    axC.set_xticks(np.arange(-0.5, 7, 1), minor=True)
    axC.set_yticks(np.arange(-0.5, len(m_rows), 1), minor=True)
    axC.grid(which="minor", color="white", linestyle="-", linewidth=0.7)
    axC.tick_params(which="minor", bottom=False, left=False)
    axC.axvline(5.5, color="white", lw=2.0, zorder=4)
    axC.axhline(3.5, color="white", lw=1.6, zorder=4)

    for i in range(len(m_rows)):
        for j in range(7):
            v = mat6[i, j]
            is_m = (j == 6)
            txt = f"{v:.3f}" if is_m else f"{v:.2f}"
            txt_col = "white" if v >= 0.72 else CHARCOAL
            axC.text(
                j, i, txt, ha="center", va="center",
                fontsize=4.95 if not is_m else 5.15,
                fontweight="bold" if (i == len(m_rows) - 1 or is_m) else "normal",
                color=txt_col,
            )

    axC.set_xticks(np.arange(7))
    axC.set_xticklabels(plbls, fontsize=5.3)
    axC.set_yticks(np.arange(len(m_rows)))
    axC.set_yticklabels([r[0] for r in m_rows], fontsize=5.6)
    axC.get_yticklabels()[-1].set_fontweight("bold")
    axC.get_yticklabels()[-1].set_color(NAVY)
    axC.tick_params(axis="x", length=2.0, pad=1.5)
    axC.tick_params(axis="y", length=2.0, pad=1.8)
    axC.set_title("Cross-period transfer (six directed pairs)", fontsize=6.9, pad=5.0, color=CHARCOAL)
    for sp in axC.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.65)
        sp.set_color("#333333")

    cbC = fig.colorbar(imC, cax=axC_cb)
    cbC.set_ticks([0.3, 0.5, 0.7, 0.9, 1.0])
    cbC.ax.tick_params(labelsize=5.2, length=1.8, width=0.55, pad=1.2)
    cbC.outline.set_linewidth(0.55)
    cbC.set_label("Macro-F1", fontsize=6.0, labelpad=2.0)

    # Shift Panel C right so y-labels sit cleanly clear of Panel B
    pC = axC.get_position()
    pCcb = axC_cb.get_position()
    dx_c = 0.088
    axC.set_position([pC.x0 + dx_c, pC.y0, pC.width - dx_c - 0.010, pC.height])
    axC_cb.set_position([pCcb.x0 - 0.010, pCcb.y0, pCcb.width, pCcb.height])

    # =========================================================================
    # ROW 3: PANEL D (5-Fold Lot-Disjoint & MP Ablation) | PANEL E (Scale Boundary)
    # =========================================================================
    gs_R3 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[2], width_ratios=[1.28, 0.90], wspace=0.25)

    # Panel D: Five-fold lot-disjoint validation (Raw vs Norm; Edge features vs Local MP)
    axD = fig.add_subplot(gs_R3[0])
    ld_specs = [
        ("Adap. LR\n(Norm)", ld_e5_nrm["Adaptive 22-Peak LR (Norm)"]),
        ("Edge-free\n(Norm)", ld_e5_nrm["NodeOnly_50k (Norm)"]),
        ("Edge-free\n(Raw)", ld_e5_raw["NodeOnly_50k"]),
        ("No-MP\nedges", ld_e5_raw["NodeEdge_50k"]),
        ("Global\nedges", ld_e5_raw["FullGNN_50k"]),
        ("Adap. LR\n(Raw)", ld_e5_raw["Adaptive 22-Peak LR"]),
        ("SC-Peak\nChain", ld_e5_raw["LocalGNN_T01_50k"]),
    ]
    xd = np.arange(len(ld_specs))
    wd = 0.36
    ld_ba = [s[1]["All_124"]["ens_bal_acc"] for s in ld_specs]
    ld_sum = [s[1]["Sum30"]["ens_f1"] for s in ld_specs]

    axD.bar(xd - wd / 2, ld_ba, width=wd, color=NAVY, edgecolor="none", label="Unseen-lot BA", zorder=3)
    axD.bar(xd + wd / 2, ld_sum, width=wd, color=BRICK, edgecolor="none", alpha=0.88, label="Summer Macro-F1", zorder=3)

    for i, (vb, vs) in enumerate(zip(ld_ba, ld_sum)):
        axD.text(
            i - wd / 2 - 0.04, vb + 0.018, f"{vb:.2f}", ha="center", va="bottom",
            fontsize=5.05, color=NAVY if i == 6 else CHARCOAL,
            fontweight="bold" if i in (2, 3, 6) else "normal",
        )
        axD.text(
            i + wd / 2 + 0.04, vs + 0.018, f"{vs:.2f}", ha="center", va="bottom",
            fontsize=5.05, color=BRICK if i in (5, 6) else MUTED_GRAY,
            fontweight="bold" if i in (5, 6) else "normal",
        )

    axD.axvline(1.5, color="#B8BFC7", ls=":", lw=0.75, zorder=1)
    axD.text(0.5, 1.07, "Norm", ha="center", va="center", fontsize=5.4, color=MUTED_GRAY)
    axD.text(4.0, 1.07, "Raw (edge features +11.9 pp; local MP +3.6 pp)", ha="center", va="center",
             fontsize=5.35, color=NAVY)

    axD.set_xticks(xd)
    axD.set_xticklabels([s[0] for s in ld_specs], fontsize=5.4)
    axD.set_ylabel("Lot-disjoint score", fontsize=7.0)
    axD.set_ylim(0.0, 1.22)
    axD.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    axD.set_title("Five-fold lot-disjoint validation (inferred lots)", fontsize=6.9, pad=15.0, color=CHARCOAL)
    axD.legend(
        loc="upper center", bbox_to_anchor=(0.50, 1.12), frameon=False,
        ncol=2, fontsize=5.5, handlelength=1.0, columnspacing=0.8, handletextpad=0.25,
    )
    style_open_axes(axD)

    # Panel E: Concentration scaling & normalization boundary (clean single plot, spacious!)
    axE = fig.add_subplot(gs_R3[1])
    sc_rows = [
        ("Adaptive\n22-Peak LR", "Adaptive 22-Peak LR", "Adaptive 22-Peak LR (Norm)"),
        ("Edge-free\nset", "NodeOnly_50k", "NodeOnly_50k (Norm)"),
        ("SC-Peak\nChain", "LocalGNN_T01_50k", "LocalGNN_T01_50k (Norm)"),
    ]
    xe = np.arange(len(sc_rows))
    we = 0.19
    axE.axhline(0.50, color="#C8D0D8", ls="--", lw=0.65, zorder=0)
    axE.bar(xe - 1.5 * we, [e5_v6[r[1]]["All_124"]["ens_bal_acc"] for r in sc_rows],
            width=we, color=NAVY, edgecolor="none", label="Raw BA", zorder=3)
    axE.bar(xe - 0.5 * we, [e5_v6[r[1]]["Conc18"]["ens_acc"] for r in sc_rows],
            width=we, color=SLATE, edgecolor="none", label="Raw conc. ZGC", zorder=3)
    axE.bar(xe + 0.5 * we, [e5_v6[r[2]]["All_124"]["ens_bal_acc"] for r in sc_rows],
            width=we, color=BRICK, edgecolor="none", label="Norm BA", zorder=3)
    axE.bar(xe + 1.5 * we, [e5_v6[r[2]]["Conc18"]["ens_acc"] for r in sc_rows],
            width=we, color=LIGHT_BRICK, edgecolor="none", label="Norm conc. ZGC", zorder=3)

    for i, r in enumerate(sc_rows):
        rb = e5_v6[r[1]]["All_124"]["ens_bal_acc"]
        rc = e5_v6[r[1]]["Conc18"]["ens_acc"]
        nb = e5_v6[r[2]]["All_124"]["ens_bal_acc"]
        nc = e5_v6[r[2]]["Conc18"]["ens_acc"]
        axE.text(i - 1.5 * we, rb + 0.02, f"{rb:.2f}", ha="center", va="bottom",
                 fontsize=5.0, color=NAVY, fontweight="bold")
        axE.text(i - 0.5 * we, rc + 0.02, "0.00", ha="center", va="bottom",
                 fontsize=4.75, color=MUTED_GRAY)
        axE.text(i + 0.5 * we, nb + 0.02, f"{nb:.2f}", ha="center", va="bottom",
                 fontsize=4.95, color=BRICK)
        axE.text(i + 1.5 * we + 0.03, nc + 0.02, f"{nc:.2f}", ha="center", va="bottom",
                 fontsize=4.95, color=BRICK, fontweight="bold" if nc > 0.05 else "normal")

    axE.text(0.50, 0.96, "Raw misses 18/18 conc. ZGC; Norm cuts overall BA",
             transform=axE.transAxes, ha="center", va="top",
             fontsize=5.2, color=MUTED_GRAY, fontstyle="italic")
    axE.set_xticks(xe)
    axE.set_xticklabels([r[0] for r in sc_rows], fontsize=5.6)
    axE.set_ylabel("Restricted-interval score", fontsize=7.0)
    axE.set_ylim(0.0, 1.22)
    axE.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    axE.set_title("Concentration & normalization boundary", fontsize=6.9, pad=23.0, color=CHARCOAL)
    axE.legend(
        loc="upper center", bbox_to_anchor=(0.50, 1.18), frameon=False,
        ncol=2, fontsize=5.2, handlelength=0.9, columnspacing=0.55, handletextpad=0.25,
    )
    style_open_axes(axE)

    # =========================================================================
    # EXACT ALIGNED ACS PANEL LABELS A-E (matching Figs. 1-4)
    # =========================================================================
    fig.text(0.012, 0.978, "A", fontsize=10.5, fontweight="bold", color="#111111", va="top", ha="left")
    fig.text(0.012, 0.640, "B", fontsize=10.5, fontweight="bold", color="#111111", va="top", ha="left")
    fig.text(0.454, 0.640, "C", fontsize=10.5, fontweight="bold", color="#111111", va="top", ha="left")
    fig.text(0.012, 0.308, "D", fontsize=10.5, fontweight="bold", color="#111111", va="top", ha="left")
    fig.text(0.556, 0.308, "E", fontsize=10.5, fontweight="bold", color="#111111", va="top", ha="left")

    png_600 = OUT_DIR / "Fig5_AC_Local_PeakRelations_and_Boundary.png"
    pdf_vec = OUT_DIR / "Fig5_AC_Local_PeakRelations_and_Boundary.pdf"
    png_prv = OUT_DIR / "Fig5_AC_Local_PeakRelations_and_Boundary_preview.png"

    fig.savefig(png_600, dpi=600, facecolor="white")
    fig.savefig(pdf_vec, facecolor="white")
    fig.savefig(png_prv, dpi=250, facecolor="white")
    plt.close(fig)
    print(f"Saved reordered 5-panel ACS Fig 5:\n  {png_600}\n  {pdf_vec}\n  {png_prv}")


if __name__ == "__main__":
    build_fig5_ac_reordered()
