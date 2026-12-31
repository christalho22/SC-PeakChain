# -*- coding: utf-8 -*-
"""
Analytical Chemistry (ACS) House-Style Figure 3 (v2 — Peer-Review Upgraded):
Peak-Apex Spectral Stability and Construction of Peak-Chain Graphs.

Upgrades implementing every rigorous peer-review recommendation:
  - Panel A (2-tier): CD-KWS relevance profile (210-400 nm) + real K=1..9 cumulative peak coverage
      (Licorice 23/24 = 95.8% at K=5; Paeonia 15/16 = 93.8% at K=4-5; no overclaim of "optimal elbow").
  - Panel B: Exact 4-decimal annotated heatmap (3 epochs x 9 constituents) of real 5-band peak-apex UV
      cosine similarity (u_hat_v vs. spring reference) -- eliminates vertical whitespace and rounding
      discrepancies (exact 0.9967 for P23, 0.9999 for P12), uses "Concentrated ZGC", and frames
      the Section 3.2 benchmark columns (P12*, P23*).
  - Panel C (2-tier visual workflow):
      Top: 5-wavelength local graph using TRUE normalized retention times (1.15-18.50 min -> [0, 1]) so
           EVERY Type 1 co-elution link strictly satisfies |dRT| <= 0.16 min (|dRTn| <= 0.0092), with a
           vertical sampling line cutting across all 5 channels at P10* (liquiritin, RTn = 0.294).
      Bottom: Real measured P10* 5-band apex response u_v -> L2 normalization (eq 5) -> unit UV vector
              u_hat_v -> 12-D node descriptor block (using "asymmetry", matching Section 2.7) + 9-D edge summary.
  - Panel D: Real reconstructed local graphs of one commercial ZGC lot across four epochs
      (Winter, Spring ref., Concentrated ZGC, Summer), replacing P14* with P12* to match Fig. 2 & Fig. 3B,
      and subtly highlighting the dense ~18 min late-gradient cluster in Summer.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle

BASE_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = BASE_DIR / "cache"
RESULTS_DIR = BASE_DIR / "results"
OUT_DIR = BASE_DIR / "figures" / "ac_style_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Exact Shared ACS Analytical Chemistry Typography & Axis Defaults (matches Fig. 1-2)
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "font.size": 8.0,
    "axes.labelsize": 7.9,
    "axes.titlesize": 8.5,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "legend.fontsize": 6.3,
    "axes.linewidth": 0.72,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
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

# Exact shared restrained ACS palette (identical to Fig. 1 & Fig. 2)
NAVY = "#1B4965"
BRICK = "#B83A2D"
TEAL = "#2A7B6F"
OCHRE = "#C4841D"
PLUM = "#7B4B94"
SLATE = "#8FA6BC"
CHARCOAL = "#1F1F1F"
MUTED_GRAY = "#666D74"
EXCL_BG = "#EFEFEF"

# 5-channel desaturated palette (ordered 223.1, 246.3, 268.4, 285.6, 376.1 nm)
CH5_COLS = [SLATE, NAVY, TEAL, BRICK, PLUM]


def style_open_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)


def build_fig3_ac_v2():
    s33 = json.loads((RESULTS_DIR / "section33_real_uv_and_k_coverage.json").read_text(encoding="utf-8"))
    df_scan = pd.read_csv(RESULTS_DIR / "single_wavelength_scan_licorice_real30.csv")
    adv = json.loads((RESULTS_DIR / "3d_advantage_summary.json").read_text(encoding="utf-8"))
    v8 = json.loads((RESULTS_DIR / "v8_new_analyses.json").read_text(encoding="utf-8"))
    ex_data = v8["part4b_real_cross_epoch_graph_examples"]

    # Extract REAL measured P10* 5-band channel-balanced UV vector for Panel C
    d_tr = np.load(CACHE_DIR / "licorice_real_30_asls.npz", allow_pickle=True)
    X_tr, y_tr, t_tr, w_tr = d_tr["X_proc"], d_tr["y"], d_tr["time_axis"], d_tr["wave_axis"]
    sel_sorted = sorted(adv["licorice_cd_kws_top5_nm"])
    sel_idx = [int(np.argmin(np.abs(w_tr - wl))) for wl in sel_sorted]
    ch_sc = np.percentile(X_tr[:, :, sel_idx], 98, axis=(0, 1)) + 1e-6
    X5_tr = X_tr[:, :, sel_idx] / ch_sc[None, None, :]
    i10 = int(np.argmin(np.abs(t_tr - 6.255)))
    u10_raw = X5_tr[y_tr == 1, i10 - 1:i10 + 2, :].mean(axis=(0, 1))
    u10_unit = u10_raw / (np.linalg.norm(u10_raw) + 1e-12)

    fig = plt.figure(figsize=(7.4, 7.20))
    outer = gridspec.GridSpec(
        2, 2,
        figure=fig,
        left=0.072, right=0.978, top=0.946, bottom=0.056,
        hspace=0.32, wspace=0.26,
        height_ratios=[0.90, 1.42],
        width_ratios=[1.02, 1.04],
    )

    # =========================================================================
    # PANEL A (2-tier): CD-KWS Relevance (210-400 nm) + Real K=1..9 Coverage
    # =========================================================================
    gs_A = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 0], height_ratios=[1.12, 1.0], hspace=0.50)

    axA1 = fig.add_subplot(gs_A[0])
    w_s, rel = df_scan["wavelength_nm"].values, df_scan["cd_kws_relevance"].values
    axA1.axvspan(210, 215, color=EXCL_BG, zorder=0)
    axA1.axvspan(380, 400, color=EXCL_BG, zorder=0)
    axA1.fill_between(w_s, 0.0, rel, color=NAVY, alpha=0.10, lw=0, zorder=1)
    axA1.plot(w_s, rel, color=NAVY, lw=1.15, zorder=2)

    lbl_pos = [
        (223.1, 223.1, 1.13, "left"),
        (246.3, 246.3, 1.13, "center"),
        (268.4, 268.4, 1.13, "center"),
        (285.6, 286.0, 1.13, "left"),
        (376.1, 376.0, 1.13, "right"),
    ]
    for sw, tx, ty, ha_a in lbl_pos:
        wi = int(np.argmin(np.abs(w_s - sw)))
        axA1.axvline(sw, color=BRICK, ls="--", lw=0.65, alpha=0.75, zorder=3, ymax=0.78)
        axA1.scatter([sw], [rel[wi]], color=BRICK, s=15, edgecolor="white", lw=0.45, zorder=5)
        axA1.text(tx, ty, f"{sw:.1f}", ha=ha_a, va="bottom", fontsize=5.7, color=BRICK)

    axA1.text(390, 0.52, "SNR\n<15", ha="center", va="center", fontsize=5.2, color=MUTED_GRAY, linespacing=0.95)
    axA1.set_xlim(210, 400)
    axA1.set_xticks([220, 260, 300, 340, 380])
    axA1.set_ylim(0.0, 1.34)
    axA1.set_yticks([0.0, 0.5, 1.0])
    axA1.set_xlabel("Wavelength (nm)", labelpad=1.5)
    axA1.set_ylabel("CD-KWS score", fontsize=7.4)
    style_open_axes(axA1)

    axA2 = fig.add_subplot(gs_A[1])
    lic_c = s33["k_cumulative_coverage"]["licorice"]
    pae_c = s33["k_cumulative_coverage"]["paeonia"]
    ks = [r["K"] for r in lic_c]
    lic_p = [r["pct"] for r in lic_c]
    pae_p = [r["pct"] for r in pae_c]

    axA2.axvline(5, color="#8C9298", ls=":", lw=0.75, zorder=1)
    axA2.plot(ks, lic_p, "-o", color=NAVY, lw=1.20, ms=3.2, markeredgecolor="white", markeredgewidth=0.35,
              label="Licorice (24 peaks)", zorder=4)
    axA2.plot(ks, pae_p, "--s", color=SLATE, lw=1.10, ms=3.0, markeredgecolor="white", markeredgewidth=0.35,
              label="Paeonia (16 peaks)", zorder=3)
    axA2.scatter([5], [lic_p[4]], color=BRICK, s=24, edgecolor="white", lw=0.55, zorder=6)
    axA2.annotate(
        "K = 5 (95.8%)", xy=(5, lic_p[4]), xytext=(5.55, 73.0),
        fontsize=6.0, color=BRICK, fontweight="bold", ha="left", va="center",
        arrowprops=dict(arrowstyle="-", lw=0.55, color=BRICK, shrinkA=0, shrinkB=2.5),
    )

    axA2.set_xlim(0.7, 9.3)
    axA2.set_xticks(ks)
    axA2.set_ylim(20, 108)
    axA2.set_yticks([25, 50, 75, 100])
    axA2.set_xlabel("Selected wavelengths (K)", labelpad=1.5)
    axA2.set_ylabel("Peak coverage (%)", fontsize=7.4)
    axA2.legend(
        loc="lower right", frameon=False, fontsize=5.9,
        handlelength=1.35, handletextpad=0.35, labelspacing=0.16,
    )
    style_open_axes(axA2)

    # =========================================================================
    # PANEL B: Exact Annotated 3x9 Heatmap of 5-Band Peak-Apex UV Cosine Stability
    # =========================================================================
    gs_B = gridspec.GridSpecFromSubplotSpec(
        3, 1, subplot_spec=outer[0, 1], height_ratios=[0.16, 1.0, 0.14], hspace=0.30
    )
    axB_hdr = fig.add_subplot(gs_B[0])
    axB_hdr.axis("off")
    axB = fig.add_subplot(gs_B[1])
    axB_cb = fig.add_subplot(gs_B[2])

    pids_b = ["P02", "P09", "P10", "P12", "P13", "P14", "P17", "P23", "P24"]
    lbls_b = ["P02†"] + [f"{p}*" for p in pids_b[1:]]
    ep_rows = [
        ("Winter_Drift", "Winter\n(Grid A)"),
        ("March_2.4x", "Concentrated\nZGC"),
        ("Summer_GridC", "Summer\n(Grid C)"),
    ]
    uv_z = s33["uv5_cosine_zgc_vs_spring"]
    mat_cos = np.zeros((len(ep_rows), len(pids_b)), dtype=float)
    mat_sd = np.zeros((len(ep_rows), len(pids_b)), dtype=float)
    for r_i, (ek, _) in enumerate(ep_rows):
        for c_i, pid in enumerate(pids_b):
            mat_cos[r_i, c_i] = uv_z[pid][ek]["mean"]
            mat_sd[r_i, c_i] = uv_z[pid][ek]["sd"]

    cmap_b = LinearSegmentedColormap.from_list(
        "acs_cos", ["#EEF3F8", "#B7CFE2", "#6A9EC2", "#2C6A94", "#1B4965"]
    )
    vmin_b, vmax_b = 0.974, 1.000
    imB = axB.imshow(mat_cos, aspect="auto", cmap=cmap_b, vmin=vmin_b, vmax=vmax_b, interpolation="nearest")

    # White cell dividers
    axB.set_xticks(np.arange(-0.5, len(pids_b), 1), minor=True)
    axB.set_yticks(np.arange(-0.5, len(ep_rows), 1), minor=True)
    axB.grid(which="minor", color="white", linestyle="-", linewidth=0.8)
    axB.tick_params(which="minor", bottom=False, left=False)

    # Exact 4-decimal numbers inside every cell (zero rounding contradiction!)
    for r_i in range(len(ep_rows)):
        for c_i in range(len(pids_b)):
            val = mat_cos[r_i, c_i]
            txt_col = "white" if val >= 0.991 else CHARCOAL
            axB.text(
                c_i, r_i, f"{val:.4f}",
                ha="center", va="center", fontsize=5.2,
                fontweight="bold" if c_i in (3, 7) else "normal",
                color=txt_col,
            )

    # Clean brick-red highlight outlines framing Section 3.2's two benchmark cases (P12* & P23*)
    for col_hi in (3, 7):
        rect = Rectangle(
            (col_hi - 0.5, -0.5), 1.0, len(ep_rows),
            fill=False, edgecolor=BRICK, linewidth=1.25, zorder=6, clip_on=False,
        )
        axB.add_patch(rect)

    # Clean top label above P12* and P23* connecting straight back to Section 3.2
    axB.text(3.0, -0.62, "Fig. 2 drift", ha="center", va="bottom", fontsize=5.5, color=BRICK)
    axB.text(7.0, -0.62, "Fig. 2 conc.", ha="center", va="bottom", fontsize=5.5, color=BRICK)

    axB.set_xticks(np.arange(len(pids_b)))
    axB.set_xticklabels(lbls_b, fontsize=6.1)
    axB.set_yticks(np.arange(len(ep_rows)))
    axB.set_yticklabels([r[1] for r in ep_rows], fontsize=6.0, linespacing=0.95)
    axB.tick_params(axis="x", pad=2.0, length=2.0)
    axB.tick_params(axis="y", pad=2.0, length=2.0)
    for sp in axB.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.65)
        sp.set_color("#333333")

    axB_hdr.text(
        0.50, 0.80,
        r"ZGC 5-band apex UV cosine similarity ($\hat{\mathbf{u}}_v$ vs. spring ref.)",
        ha="center", va="center", fontsize=6.7, color=CHARCOAL,
    )

    cbB = fig.colorbar(imB, cax=axB_cb, orientation="horizontal")
    cbB.set_ticks([0.975, 0.985, 0.995, 1.000])
    cbB.set_ticklabels(["0.975", "0.985", "0.995", "1.000"])
    cbB.ax.tick_params(labelsize=5.8, length=2.0, width=0.55, pad=1.5)
    cbB.outline.set_linewidth(0.55)
    cbB.set_label(
        f"8-std mean: Winter {s33['zgc_8std_means']['Winter_Drift']:.4f} | "
        f"Conc. ZGC {s33['zgc_8std_means']['March_2.4x']:.4f} | "
        f"Summer {s33['zgc_8std_means']['Summer_GridC']:.4f}",
        fontsize=5.6, labelpad=2.5, color="#444444",
    )

    # =========================================================================
    # PANEL C (2-tier): Exact Geometry Graph + Visual 5-λ Apex UV Extraction -> 12-D Node
    # =========================================================================
    gs_C = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer[1, 0], height_ratios=[1.34, 1.06], hspace=0.52
    )

    # C-top: 5-channel local peak-chain graph at EXACT true normalized RT coordinates
    # Analytical span: 1.15-18.50 min (17.35 min) => |dRT| <= 0.16 min <=> |dRTn| <= 0.0092
    axC1 = fig.add_subplot(gs_C[0])
    t0_min, t1_min = 1.15, 18.50
    span_min = t1_min - t0_min
    rt_n = lambda rt_m: (rt_m - t0_min) / span_min

    # Exact representative peak RT_n coordinates:
    # P02: 1.68 -> 0.031, P04: 3.27 -> 0.122, P10: 6.26 -> 0.294,
    # P12: 9.61 -> 0.488, P14: 10.32 -> 0.529, P23: 15.55 -> 0.830
    x_p02 = rt_n(1.680)
    x_p04 = rt_n(3.271)
    x_p10 = rt_n(6.255)
    x_p12 = rt_n(9.606)
    x_p14 = rt_n(10.323)
    x_p23 = rt_n(15.549)

    # Small realistic cross-channel apex jitter <= 0.004 (<= 0.07 min < 0.16 min threshold!)
    y_lvls = [4.00, 3.16, 2.32, 1.48, 0.64]
    w_lbls = [f"{sw:.1f} nm" for sw in sel_sorted]
    pk_coords = [
        [x_p04, x_p10 - 0.002, x_p14 + 0.002, x_p23 - 0.001],          # 223.1 nm
        [x_p04 + 0.002, x_p10, x_p14, x_p23],                          # 246.3 nm
        [x_p04 - 0.002, x_p10 + 0.002, x_p14 - 0.002, x_p23 + 0.002],  # 268.4 nm
        [x_p02, x_p10, x_p14 + 0.001],                                 # 285.6 nm
        [x_p12, x_p14],                                                # 376.1 nm
    ]

    tg = np.linspace(0.0, 1.0, 300)
    for lvl, pxs, col, wlbl in zip(y_lvls, pk_coords, CH5_COLS, w_lbls):
        crv = sum(0.28 * np.exp(-0.5 * ((tg - px) / 0.014) ** 2) for px in pxs)
        axC1.plot(tg, lvl + crv, color=col, lw=0.80, alpha=0.45)
        axC1.text(-0.025, lvl + 0.10, wlbl, ha="right", va="center", fontsize=5.8, color=col)

    # Vertical 5-channel apex sampling line slicing directly through P10* (RTn = 0.294)
    axC1.axvline(x_p10, color=BRICK, ls=":", lw=1.05, alpha=0.90, zorder=1)
    axC1.text(x_p10, 4.66, "5-λ apex slice (P10*)", ha="center", va="bottom",
              fontsize=5.6, color=BRICK, fontweight="bold")

    # Type 0: intra-wavelength elution chain
    for lvl, pxs in zip(y_lvls, pk_coords):
        for j in range(len(pxs) - 1):
            axC1.plot([pxs[j], pxs[j + 1]], [lvl + 0.28, lvl + 0.28], color=NAVY, lw=1.10, zorder=3)

    # Type 1: strictly enforced |dRT_n| <= 0.16 / 17.35 = 0.00922!
    tol_n = 0.16 / span_min
    for k1 in range(len(y_lvls)):
        for k2 in range(k1 + 1, len(y_lvls)):
            for x1 in pk_coords[k1]:
                for x2 in pk_coords[k2]:
                    if abs(x1 - x2) <= tol_n:
                        axC1.plot([x1, x2], [y_lvls[k1] + 0.28, y_lvls[k2] + 0.28],
                                  color=TEAL, lw=0.85, ls="--", alpha=0.78, zorder=2)

    for lvl, pxs, col in zip(y_lvls, pk_coords, CH5_COLS):
        axC1.scatter(pxs, [lvl + 0.28] * len(pxs), s=20, color=col, edgecolor="white", lw=0.5, zorder=5)

    # Highlight all 5 sampled wavelengths along P10*'s vertical slice (4 detected peaks + baseline 376.1 nm)
    axC1.scatter([x_p10] * 4, [y_lvls[k] + 0.28 for k in range(4)], s=28,
                 facecolors="none", edgecolors=BRICK, lw=0.75, zorder=6)
    axC1.scatter([x_p10], [y_lvls[4]], s=20,
                 facecolors="white", edgecolors=BRICK, lw=0.75, zorder=6)

    axC1.text(x_p02, y_lvls[3] - 0.14, "P02†", ha="center", va="top", fontsize=5.8, color=CHARCOAL)
    axC1.text(x_p12 - 0.015, y_lvls[4] - 0.14, "P12*", ha="right", va="top", fontsize=5.8, color=CHARCOAL)
    axC1.text(x_p14 + 0.015, y_lvls[4] - 0.14, "P14*", ha="left", va="top", fontsize=5.8, color=CHARCOAL)
    axC1.text(x_p23 + 0.02, y_lvls[1] + 0.35, "P23*", ha="left", va="bottom", fontsize=5.8, color=CHARCOAL)

    leg_c = [
        Line2D([0], [0], color=NAVY, lw=1.15, label="Type 0: elution chain"),
        Line2D([0], [0], color=TEAL, lw=0.95, ls="--", label="Type 1: co-elution (|ΔRT| ≤ 0.16 min)"),
    ]
    axC1.legend(
        handles=leg_c, loc="lower center", bbox_to_anchor=(0.48, 1.03),
        frameon=False, ncol=2, fontsize=5.6, handlelength=1.2, columnspacing=0.6, handletextpad=0.3,
    )
    axC1.set_xlim(-0.02, 0.98)
    axC1.set_ylim(0.15, 4.90)
    axC1.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axC1.set_xlabel("Normalized retention time (1.15–18.50 min)", labelpad=1.5, fontsize=7.2)
    axC1.set_yticks([])
    style_open_axes(axC1)
    axC1.spines["left"].set_visible(False)

    # C-bottom: Visual 5-λ Apex UV Extraction -> L2 Norm -> 12-D Node + 9-D Edge Composition
    gs_C2 = gridspec.GridSpecFromSubplotSpec(
        2, 2, subplot_spec=gs_C[1], height_ratios=[1.0, 0.56], width_ratios=[1.0, 1.0],
        wspace=0.68, hspace=0.62,
    )
    axC_u1 = fig.add_subplot(gs_C2[0, 0])
    axC_u2 = fig.add_subplot(gs_C2[0, 1])
    axC_vec = fig.add_subplot(gs_C2[1, :])

    wl_short = ["223", "246", "268", "286", "376"]
    xu = np.arange(5)

    axC_u1.bar(xu, u10_raw, width=0.62, color=CH5_COLS, edgecolor="none")
    axC_u1.set_xticks(xu)
    axC_u1.set_xticklabels(wl_short, fontsize=5.3)
    axC_u1.set_ylim(0, 15.2)
    axC_u1.set_yticks([0, 7, 14])
    axC_u1.tick_params(axis="y", labelsize=5.5, length=2.0, pad=1.5)
    axC_u1.tick_params(axis="x", length=2.0, pad=1.5)
    axC_u1.set_xlabel("Wavelength (nm)", fontsize=5.6, labelpad=1.5)
    axC_u1.set_ylabel(r"Scaled $\mathbf{u}_v$", fontsize=6.1, labelpad=1.5)
    axC_u1.set_title(r"P10* 5-λ apex response $\mathbf{u}_v$", fontsize=6.0, pad=3.0, color=CHARCOAL)
    style_open_axes(axC_u1)

    axC_u2.bar(xu, u10_unit, width=0.62, color=CH5_COLS, edgecolor="none")
    axC_u2.set_xticks(xu)
    axC_u2.set_xticklabels(wl_short, fontsize=5.3)
    axC_u2.set_ylim(0, 0.95)
    axC_u2.set_yticks([0.0, 0.4, 0.8])
    axC_u2.tick_params(axis="y", labelsize=5.5, length=2.0, pad=1.5)
    axC_u2.tick_params(axis="x", length=2.0, pad=1.5)
    axC_u2.set_xlabel("Wavelength (nm)", fontsize=5.6, labelpad=1.5)
    axC_u2.set_ylabel(r"$\hat{\mathbf{u}}_v$", fontsize=6.4, labelpad=1.2)
    axC_u2.set_title(r"$L_2$-normalized $\hat{\mathbf{u}}_v$ ($\|\hat{\mathbf{u}}_v\|_2=1$)", fontsize=6.0, pad=3.0, color=NAVY)
    style_open_axes(axC_u2)

    # Clean horizontal arrow centered strictly in the clear gap between axC_u1 and axC_u2's y-label
    p1 = axC_u1.get_position()
    p2 = axC_u2.get_position()
    y_mid_u = 0.5 * (p1.y0 + p1.y1)
    x_arr_l = p1.x1 + 0.008
    x_arr_r = p2.x0 - 0.044
    fig.text(
        0.5 * (x_arr_l + x_arr_r), y_mid_u + 0.009,
        r"$L_2$ norm" + "\n(eq 5)", ha="center", va="bottom", fontsize=5.35, color=BRICK, linespacing=1.0,
    )
    fig.add_artist(plt.annotate(
        "", xy=(x_arr_r, y_mid_u), xytext=(x_arr_l, y_mid_u),
        xycoords="figure fraction", textcoords="figure fraction",
        arrowprops=dict(arrowstyle="->", lw=0.95, color=BRICK),
    ))

    # Clean 12-D node vector visual block + 9-D edge summary (using "asymmetry"!)
    axC_vec.set_xlim(0, 12)
    axC_vec.set_ylim(0, 2.2)
    axC_vec.axis("off")

    # 7 chromatographic dims (slate) + 5 UV dims (CH5_COLS)
    chrom_box = Rectangle((0.0, 1.15), 7.0, 0.92, facecolor="#EDF2F7", edgecolor=NAVY, lw=0.65)
    axC_vec.add_patch(chrom_box)
    axC_vec.text(
        3.5, 1.61,
        r"7 chrom: $t_v, \lambda_v, h_v, a_v, r_v$, FWHM, asymmetry",
        ha="center", va="center", fontsize=5.35, color=CHARCOAL,
    )
    for k_i in range(5):
        ub = Rectangle((7.0 + k_i, 1.15), 1.0, 0.92, facecolor=CH5_COLS[k_i], edgecolor="white", lw=0.6, alpha=0.88)
        axC_vec.add_patch(ub)
        axC_vec.text(7.5 + k_i, 1.61, rf"$\hat{{u}}_{{{k_i+1}}}$", ha="center", va="center",
                     fontsize=5.4, color="white", fontweight="bold")
    axC_vec.text(
        6.0, 0.45,
        r"Node $\mathbf{x}_v \in \mathbb{R}^{12}$ (eq 6)   |   "
        r"Edge $\mathbf{e}_{u\to v} \in \mathbb{R}^{9}$ (eq 7): $|\Delta t|, \Delta t, |\Delta \lambda|$, log $h/a$ ratios, $\hat{\mathbf{u}}_u^{\mathrm{T}}\hat{\mathbf{u}}_v$, type",
        ha="center", va="center", fontsize=5.25, color="#333333",
    )

    # =========================================================================
    # PANEL D: Real Constructed Local Graphs of One ZGC Lot Across Four Epochs
    # (P14* replaced by P12*; March renamed Concentrated ZGC; ~18 min Summer cluster highlighted)
    # =========================================================================
    gs_D = gridspec.GridSpecFromSubplotSpec(4, 1, subplot_spec=outer[1, 1], hspace=0.22)
    ep_order = [
        ("Winter_Drift", "Winter (+0.55 min, Grid A)"),
        ("Spring_Ref", "Spring ref. (Grid B)"),
        ("March_2.4x", "Concentrated ZGC"),
        ("Summer_Recal", "Summer (Grid C)"),
    ]
    # Matches Figure 2 & Figure 3B benchmark cases: P02, P10, P12, P23!
    ref_guides = [(1.680, "P02†"), (6.255, "P10*"), (9.606, "P12*"), (15.549, "P23*")]

    for idx_e, (ek, ettl) in enumerate(ep_order):
        ax = fig.add_subplot(gs_D[idx_e])
        ex = ex_data["examples"][ek]
        rts, wls = np.array(ex["node_rt_min"]), np.array(ex["node_wave_nm"])
        ys = np.array([int(np.argmin(np.abs(np.array(sel_sorted) - ww))) for ww in wls], dtype=float)

        for r_rt, r_lbl in ref_guides:
            ax.axvline(r_rt, color="#DCE1E7", ls=":", lw=0.6, zorder=0)
            if idx_e == 0:
                ax.text(r_rt, 6.45, r_lbl, ha="center", va="bottom",
                        fontsize=5.5, color=BRICK if r_lbl in ("P12*", "P23*") else MUTED_GRAY)

        # Highlight dense additional late-eluting peaks near 18 min in Summer
        if ek == "Summer_Recal":
            ax.axvspan(17.55, 18.55, color="#F7E4E2", alpha=0.88, zorder=0)
            ax.text(
                17.42, 6.22, "additional late-eluting peaks",
                ha="right", va="top", fontsize=5.15, fontstyle="italic",
                color=BRICK,
            )

        for u, v in ex["edges_t0"]:
            ax.plot([rts[u], rts[v]], [ys[u], ys[v]], color=NAVY, lw=0.55, alpha=0.48, zorder=2)
        for u, v in ex["edges_t1"]:
            ax.plot([rts[u], rts[v]], [ys[u], ys[v]], color=TEAL, lw=0.52, ls="--", alpha=0.58, zorder=1)
        ax.scatter(rts, ys, c=[CH5_COLS[int(yi)] for yi in ys], s=9.5, edgecolor="white", lw=0.22, zorder=4)

        ax.set_xlim(1.0, 18.7)
        ax.set_ylim(-0.65, 6.50)
        ax.set_yticks([0, 2, 4])
        ax.set_yticklabels(["223", "268", "376"], fontsize=5.5)
        ax.text(
            0.01, 0.96,
            f"{ettl}  (|V|={ex['n_nodes']}, T0={ex['n_t0_edges']}, T1={ex['n_t1_edges']})",
            transform=ax.transAxes, ha="left", va="top",
            fontsize=5.5, color=CHARCOAL,
            bbox=dict(fc="white", ec="none", pad=0.3, alpha=0.90),
        )
        style_open_axes(ax)
        if idx_e < 3:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel("Measured retention time (min)")
            ax.set_xticks([2, 6, 10, 14, 18])

    fig.text(0.506, 0.312, "Selected wavelength (nm)", va="center", ha="center", rotation=90, fontsize=7.5)

    # =========================================================================
    # EXACT ALIGNED PANEL LABELS (matching Fig. 1 & Fig. 2)
    # =========================================================================
    fig.text(0.012, 0.976, "A", fontsize=10.5, fontweight="bold", color="#111111", va="top", ha="left")
    fig.text(0.498, 0.976, "B", fontsize=10.5, fontweight="bold", color="#111111", va="top", ha="left")
    fig.text(0.012, 0.562, "C", fontsize=10.5, fontweight="bold", color="#111111", va="top", ha="left")
    fig.text(0.498, 0.562, "D", fontsize=10.5, fontweight="bold", color="#111111", va="top", ha="left")

    png_600 = OUT_DIR / "Fig3_AC_PeakChain_Graph_Construction.png"
    pdf_vec = OUT_DIR / "Fig3_AC_PeakChain_Graph_Construction.pdf"
    png_prv = OUT_DIR / "Fig3_AC_PeakChain_Graph_Construction_preview.png"

    fig.savefig(png_600, dpi=600, facecolor="white")
    fig.savefig(pdf_vec, facecolor="white")
    fig.savefig(png_prv, dpi=250, facecolor="white")
    plt.close(fig)
    print(f"Saved peer-review upgraded AC Fig 3:\n  {png_600}\n  {pdf_vec}\n  {png_prv}")


if __name__ == "__main__":
    build_fig3_ac_v2()
