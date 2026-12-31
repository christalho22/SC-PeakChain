# -*- coding: utf-8 -*-
"""
Analytical Chemistry (ACS) House-Style Figure 2:
Longitudinal Drift Inverts Fixed-Window Fold-Changes.

Design principles (matching Fig. 1 ACS double-column print standard):
  - Exact double-column print width (7.4 in x 6.45 in); native Arial sans-serif (6-10.5 pt).
  - Strictly sequential A -> B -> C -> D layout matching Section 3.2:
      A: Six-month retention-time shifts (dRT) and multi-peak response scaling across 12 batches (n = 154).
      B: Three-epoch ZGC/GC consistency across all 8 MSI Level 1 standards (Winter fixed collapse vs. adaptive).
      C: Summer (June 21) ZGC/GC ratios across all 8 standards (fixed +/-0.12 min chord vs. adaptive vs. apex height).
      D: Measured Summer P12 (361.2 nm) traces illustrating the geometric chord-baseline reversal mechanism.
  - Zero AI narrative titles, zero pastel rainbow backgrounds, zero boxed speech bubbles/exclamation marks.
  - TrueType vector PDF (fonttype=42) + 600-DPI PNG + 250-DPI preview PNG.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

BASE_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = BASE_DIR / "cache"
RESULTS_DIR = BASE_DIR / "results"
OUT_DIR = BASE_DIR / "figures" / "ac_style_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Exact Shared ACS Analytical Chemistry Typography & Axis Defaults (matches Fig. 1)
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "font.size": 8.0,
    "axes.labelsize": 8.2,
    "axes.titlesize": 8.5,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.6,
    "axes.linewidth": 0.72,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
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

# Exact shared restrained ACS palette (identical to Fig. 1)
NAVY = "#1B4965"       # GC / P10 / Apex height / Spring ref
BRICK = "#B83A2D"      # ZGC / P14 / Fixed-window distortion
TEAL = "#2A7B6F"       # Adaptive integration / P23
SLATE = "#8FA6BC"      # Winter adaptive / secondary
PLUM = "#7B4B94"       # P02 near t0
BAR_GRAY = "#CFD6DE"   # Response scaling bars
WIN_FILL = "#EEF1F5"   # Neutral fixed-window band in Panel D
CHARCOAL = "#1F1F1F"
MUTED_GRAY = "#666D74"


def style_open_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)


def build_fig2_ac():
    lg_v5 = json.loads((RESULTS_DIR / "longitudinal_154_real_results.json").read_text(encoding="utf-8"))
    lg_v6 = json.loads((RESULTS_DIR / "longitudinal_v6_adaptive_norm_results.json").read_text(encoding="utf-8"))
    df_fld = pd.DataFrame(lg_v5["folder_drift_summary"])
    df_8 = pd.read_csv(RESULTS_DIR / "longitudinal_8standards_3epoch_audit.csv")

    npz = np.load(CACHE_DIR / "licorice_longitudinal_6month_asls.npz", allow_pickle=True)
    X_all, fld_all, t_ax, w_ax = npz["X_proc"], npz["folders"], npz["time_axis"], npz["wave_axis"]
    w361 = int(np.argmin(np.abs(w_ax - 361.2)))
    tm_p12 = (t_ax >= 9.38) & (t_ax <= 9.88)
    t_p12 = t_ax[tm_p12]
    tr_gc_p12 = X_all[(fld_all == "GC(2022.6.21)") & (X_all.max(axis=(1, 2)) >= 0.10)][:, tm_p12, w361].mean(axis=0)
    tr_zgc_p12 = X_all[(fld_all == "ZGC(2022.6.21)") & (X_all.max(axis=(1, 2)) >= 0.10)][:, tm_p12, w361].mean(axis=0)
    npz.close()
    del X_all

    df_endog = df_8[~df_8["Peak_ID"].isin(["P01", "P02"])].reset_index(drop=True)
    std_labels = [f"{pid}*" for pid in df_endog["Peak_ID"].tolist()]

    fig = plt.figure(figsize=(7.4, 6.45))
    outer = gridspec.GridSpec(
        2, 2,
        figure=fig,
        left=0.075, right=0.970, top=0.890, bottom=0.085,
        hspace=0.39, wspace=0.30,
        height_ratios=[1.02, 1.00],
        width_ratios=[1.08, 1.00],
    )

    # =========================================================================
    # PANEL A: Six-Month Retention Drift & Multi-Peak Response Scaling (n=154)
    # =========================================================================
    axA = fig.add_subplot(outer[0, 0])
    x_f = np.arange(len(df_fld))
    batch_lbls = [
        "Dec 26\nZGC", "Dec 27\nZGC", "Jan 3\nZGC", "Jan 9\nGC", "Jan 14\nZGC",
        "Mar 23\nZGC", "Mar 30\nZGC", "Apr 12\nGC*", "Apr 12\nZGC*", "Apr 16\nZGC",
        "Jun 21\nGC", "Jun 21\nZGC",
    ]

    # Subtle vertical dashed dividers between PDA calibration grids (no rainbow pastel bands)
    axA.axvline(6.5, color="#B0B7C0", ls="--", lw=0.65, zorder=1)
    axA.axvline(9.5, color="#B0B7C0", ls="--", lw=0.65, zorder=1)
    axA.text(3.0, 0.615, "Grid A", ha="center", va="top", fontsize=6.4, color=MUTED_GRAY)
    axA.text(8.0, 0.615, "Grid B (Ref.)", ha="center", va="top", fontsize=6.4, color=MUTED_GRAY)
    axA.text(10.5, 0.615, "Grid C", ha="center", va="top", fontsize=6.4, color=MUTED_GRAY)

    # Reference zero & +/-0.12 min fixed-window boundary
    axA.axhline(0.0, color="#8C9298", ls="-", lw=0.55, zorder=1)
    axA.axhline(0.12, color=BRICK, ls=":", lw=0.80, alpha=0.80, zorder=2)
    axA.text(5.5, 0.132, "±0.12 min window", ha="center", va="bottom",
             fontsize=5.8, fontstyle="italic", color=BRICK,
             bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.72), zorder=6)

    # Secondary axis: multi-peak response scaling bars (drawn behind curves)
    axA2 = axA.twinx()
    axA2.bar(
        x_f, df_fld["Conc_Factor_vs_TrainSameClass"].values,
        width=0.46, color=BAR_GRAY, alpha=0.62, edgecolor="none", zorder=1,
        label="Response ratio",
    )
    c_med = lg_v6["part1_multipeak_conc_summary"]
    axA2.text(
        5.42, 2.66,
        f"8-std median\n{c_med['8_MSI_L1_323_median']:.2f}–{c_med['8_MSI_L1_330_median']:.2f}×",
        ha="center", va="bottom", fontsize=5.8, color="#495057", linespacing=1.05,
    )
    axA2.set_ylabel("Response scaling ratio", fontsize=7.8, color="#5A626A", labelpad=3.0)
    axA2.set_ylim(0.0, 3.45)
    axA2.set_yticks([0, 1, 2, 3])
    axA2.tick_params(axis="y", colors="#5A626A", labelsize=6.9, length=2.5, width=0.6)
    axA2.spines["top"].set_visible(False)
    axA2.spines["left"].set_visible(False)
    axA2.spines["right"].set_color("#7A828A")
    axA2.spines["right"].set_linewidth(0.65)
    axA2.set_zorder(1)

    # Put axA in front of axA2 so retention curves render cleanly over bars
    axA.set_zorder(2)
    axA.patch.set_visible(False)

    axA.plot(x_f, df_fld["dRT_P14_min"], "-o", color=BRICK, lw=1.25, ms=3.2,
             markeredgecolor="white", markeredgewidth=0.35, label="P14* ΔRT", zorder=5)
    axA.plot(x_f, df_fld["dRT_P10_min"], "-s", color=NAVY, lw=1.20, ms=3.0,
             markeredgecolor="white", markeredgewidth=0.35, label="P10* ΔRT", zorder=5)
    axA.plot(x_f, df_fld["dRT_P23_min"], "-^", color=TEAL, lw=1.15, ms=3.3,
             markeredgecolor="white", markeredgewidth=0.35, label="P23* ΔRT", zorder=5)
    m_p02 = ~df_fld["dRT_P02_min"].isna()
    axA.plot(x_f[m_p02], df_fld.loc[m_p02, "dRT_P02_min"], ":D", color=PLUM, lw=1.0, ms=2.7,
             markeredgecolor="white", markeredgewidth=0.3, label="P02† ΔRT", zorder=4)

    axA.set_xlim(-0.6, 11.6)
    axA.set_xticks(x_f)
    axA.set_xticklabels(batch_lbls, fontsize=5.3, linespacing=0.95)
    axA.tick_params(axis="x", pad=2.0)
    axA.set_ylabel(r"Retention-time shift, $\Delta$RT (min)")
    axA.set_ylim(-0.06, 0.64)
    axA.set_yticks([0.0, 0.2, 0.4, 0.6])
    style_open_axes(axA)

    h1, l1 = axA.get_legend_handles_labels()
    h2, l2 = axA2.get_legend_handles_labels()
    axA.legend(
        h1 + h2, l1 + l2,
        loc="lower center", bbox_to_anchor=(0.48, 1.02),
        frameon=False, ncol=3, fontsize=6.1,
        handlelength=1.25, handletextpad=0.35, columnspacing=0.65, labelspacing=0.22,
    )

    # =========================================================================
    # PANEL B: Three-Epoch Consistency Across All 8 Level 1 Standards
    # =========================================================================
    axB = fig.add_subplot(outer[0, 1])
    xb = np.arange(len(df_endog))
    wb = 0.25

    w_fix_raw = df_endog["Winter_FC_fixed"].values.astype(float)
    w_fix_log = np.log2(np.clip(w_fix_raw, 0.01, 200.0))
    w_adp_log = np.log2(df_endog["Winter_FC_adap"].values.astype(float))
    s_adp_log = np.log2(df_endog["Summer_FC_adap"].values.astype(float))
    spr_adp_log = np.log2(df_endog["Spring_FC_adap"].values.astype(float))

    axB.axhline(0.0, color="#6E757C", ls="--", lw=0.65, zorder=1)
    axB.bar(xb - wb, w_fix_log, width=wb, color=BRICK, alpha=0.88, edgecolor="none", label="Winter fixed (±0.12 min)")
    axB.bar(xb, w_adp_log, width=wb, color=SLATE, edgecolor="none", label="Winter adaptive")
    axB.bar(xb + wb, s_adp_log, width=wb, color=TEAL, edgecolor="none", label="Summer adaptive")
    axB.scatter(
        xb + 0.04, spr_adp_log,
        color=NAVY, marker="D", s=16, zorder=6, edgecolor="white", lw=0.45,
        label="Spring adaptive (ref.)",
    )

    # Clean, concise exact value labels on distorted Winter fixed bars
    for i, raw_v in enumerate(w_fix_raw):
        if raw_v >= 10.0:
            lbl_v = f"{raw_v:.1f}×"
        elif raw_v >= 0.01:
            lbl_v = f"{raw_v:.2f}×"
        else:
            lbl_v = "0.00×"
        y_off = 0.26 if w_fix_log[i] >= 0 else -0.28
        axB.text(
            i - wb, w_fix_log[i] + y_off, lbl_v,
            ha="center", va="bottom" if w_fix_log[i] >= 0 else "top",
            fontsize=5.5, color=BRICK,
        )

    axB.set_xticks(xb)
    axB.set_xticklabels(std_labels, fontsize=6.7)
    axB.set_ylabel(r"$\log_{2}$(ZGC / GC fold change)")
    axB.set_ylim(-8.3, 8.2)
    axB.set_yticks([-8, -4, 0, 4, 8])
    style_open_axes(axB)

    axB.legend(
        loc="lower center", bbox_to_anchor=(0.48, 1.02),
        frameon=False, ncol=2, fontsize=6.1,
        handlelength=1.15, handletextpad=0.35, columnspacing=0.65, labelspacing=0.22,
    )

    # =========================================================================
    # PANEL C: Summer (June 21) All 8 Standards — Fixed vs. Adaptive vs. Height
    # =========================================================================
    axC = fig.add_subplot(outer[1, 0])
    xc = np.arange(len(df_endog))
    wc = 0.25

    axC.axhline(1.0, color="#6E757C", ls="--", lw=0.65, zorder=1)
    axC.bar(xc - wc, df_endog["Summer_FC_fixed"], width=wc, color=BRICK, alpha=0.88,
            edgecolor="none", label="Fixed ±0.12 min chord")
    axC.bar(xc, df_endog["Summer_FC_adap"], width=wc, color=TEAL, edgecolor="none",
            label="Adaptive apex chord")
    axC.bar(xc + wc, df_endog["Summer_FC_height"], width=wc, color=NAVY, edgecolor="none",
            label="Apex height")

    # Minimal numeric callouts only on the 3 reversed peaks + unchanged P24
    for i, r in df_endog.iterrows():
        pid = r["Peak_ID"]
        if pid in ("P12", "P13", "P14"):
            axC.text(
                i - wc, r["Summer_FC_fixed"] + 0.025, f"{r['Summer_FC_fixed']:.2f}",
                ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=BRICK,
            )
            axC.text(
                i, r["Summer_FC_adap"] + 0.02, f"{r['Summer_FC_adap']:.2f}",
                ha="center", va="bottom", fontsize=5.6, color=TEAL,
            )
        elif pid == "P24":
            axC.text(
                i, r["Summer_FC_height"] + 0.025, "1.02",
                ha="center", va="bottom", fontsize=5.6, color=MUTED_GRAY,
            )

    axC.set_xticks(xc)
    axC.set_xticklabels(std_labels, fontsize=6.7)
    axC.set_xlabel("Standard-confirmed peak (MSI Level 1)")
    axC.set_ylabel("Summer ZGC / GC ratio")
    axC.set_ylim(0.0, 1.66)
    axC.set_yticks([0.0, 0.4, 0.8, 1.0, 1.2, 1.6])
    style_open_axes(axC)

    axC.legend(
        loc="lower center", bbox_to_anchor=(0.48, 1.01),
        frameon=False, ncol=3, fontsize=6.0,
        handlelength=1.05, handletextpad=0.30, columnspacing=0.55,
    )

    # =========================================================================
    # PANEL D: Geometric Mechanism of Fixed-Window Chord Reversal (Summer P12)
    # =========================================================================
    axD = fig.add_subplot(outer[1, 1])
    rt_ref = 9.606
    w_lo, w_hi = rt_ref - 0.12, rt_ref + 0.12

    axD.axvspan(w_lo, w_hi, color=WIN_FILL, alpha=0.90, zorder=0, label="Fixed ±0.12 min window")
    axD.axvline(w_lo, color="#9AA0A6", ls="--", lw=0.65, zorder=1)
    axD.axvline(w_hi, color="#9AA0A6", ls="--", lw=0.65, zorder=1)
    axD.axvline(rt_ref, color="#7A828A", ls=":", lw=0.75, zorder=1, label="Spring ref. (9.606 min)")

    axD.plot(t_p12, tr_gc_p12, color=NAVY, lw=1.35, label="Summer GC (361.2 nm)", zorder=4)
    axD.plot(t_p12, tr_zgc_p12, color=BRICK, lw=1.35, label="Summer ZGC (361.2 nm)", zorder=4)

    fm = (t_p12 >= w_lo) & (t_p12 <= w_hi)
    tf, y_gc_f, y_zgc_f = t_p12[fm], tr_gc_p12[fm], tr_zgc_p12[fm]
    ch_gc = np.linspace(y_gc_f[0], y_gc_f[-1], len(tf))
    ch_zgc = np.linspace(y_zgc_f[0], y_zgc_f[-1], len(tf))

    axD.plot(tf, ch_gc, color=NAVY, ls="--", lw=1.0, zorder=5)
    axD.plot(tf, ch_zgc, color=BRICK, ls="--", lw=1.0, zorder=5)
    axD.fill_between(tf, ch_gc, np.maximum(y_gc_f, ch_gc), color=NAVY, alpha=0.14, lw=0, zorder=2)

    i_gc_max, i_zgc_max = int(np.argmax(tr_gc_p12)), int(np.argmax(tr_zgc_p12))
    axD.scatter(
        [t_p12[i_gc_max], t_p12[i_zgc_max]],
        [tr_gc_p12[i_gc_max], tr_zgc_p12[i_zgc_max]],
        color=[NAVY, BRICK], s=22, edgecolor="white", lw=0.5, zorder=6,
    )

    # Clean, frameless analytical annotations (zero boxes, zero exclamation marks)
    axD.annotate(
        "GC apex +0.068 min\n(+1.73 s vs. ZGC)",
        xy=(t_p12[i_gc_max], tr_gc_p12[i_gc_max]),
        xytext=(9.402, 0.126),
        fontsize=6.0, color=CHARCOAL, ha="left", va="center", linespacing=1.1,
        bbox=dict(fc="white", ec="none", pad=0.8, alpha=0.85),
        arrowprops=dict(arrowstyle="-", lw=0.55, color=MUTED_GRAY, shrinkA=0, shrinkB=2.5),
    )
    axD.annotate(
        "0.009 min margin;\nhoisted chord cuts\nGC area",
        xy=(tf[-1], y_gc_f[-1]),
        xytext=(9.748, 0.088),
        fontsize=6.0, color=BRICK, ha="left", va="center", linespacing=1.1,
        arrowprops=dict(arrowstyle="-", lw=0.55, color=BRICK, shrinkA=0, shrinkB=2.0),
    )

    axD.set_xlim(9.39, 9.88)
    axD.set_xticks([9.4, 9.5, 9.6, 9.7, 9.8])
    axD.set_ylim(-0.003, 0.155)
    axD.set_yticks([0.00, 0.04, 0.08, 0.12])
    axD.set_xlabel("Retention time around P12* (min)")
    axD.set_ylabel("Absorbance at 361.2 nm (AU)")
    style_open_axes(axD)

    axD.legend(
        loc="lower center", bbox_to_anchor=(0.49, 1.01),
        frameon=False, ncol=2, fontsize=6.0,
        handlelength=1.15, handletextpad=0.35, columnspacing=0.65, labelspacing=0.20,
    )

    # =========================================================================
    # EXACT ALIGNED PANEL LABELS (matching Fig. 1)
    # =========================================================================
    fig.text(0.015, 0.960, "A", fontsize=10.5, fontweight="bold", color="#111111", va="top", ha="left")
    fig.text(0.515, 0.960, "B", fontsize=10.5, fontweight="bold", color="#111111", va="top", ha="left")
    fig.text(0.015, 0.478, "C", fontsize=10.5, fontweight="bold", color="#111111", va="top", ha="left")
    fig.text(0.515, 0.478, "D", fontsize=10.5, fontweight="bold", color="#111111", va="top", ha="left")

    png_600 = OUT_DIR / "Fig2_AC_Longitudinal_Drift_and_Integration.png"
    pdf_vec = OUT_DIR / "Fig2_AC_Longitudinal_Drift_and_Integration.pdf"
    png_prv = OUT_DIR / "Fig2_AC_Longitudinal_Drift_and_Integration_preview.png"

    fig.savefig(png_600, dpi=600, facecolor="white")
    fig.savefig(pdf_vec, facecolor="white")
    fig.savefig(png_prv, dpi=250, facecolor="white")
    plt.close(fig)

    print(f"Saved AC Fig 2:\n  {png_600}\n  {pdf_vec}\n  {png_prv}")


if __name__ == "__main__":
    build_fig2_ac()
