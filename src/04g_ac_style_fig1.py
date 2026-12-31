# -*- coding: utf-8 -*-
"""
Analytical Chemistry (ACS) House-Style Figure 1:
Multiwavelength Fusion Expands Differential Peak Coverage.

Design principles (ACS Analytical Chemistry double-column print standard):
  - Exact double-column print width (7.4 in x 6.35 in); native Arial sans-serif (7-10.5 pt).
  - Zero "AI dashboard" narrative subplot titles, zero red X clutter, zero heavy gridlines.
  - Restrained, desaturated, colorblind-safe scientific palette (Prussian navy & terracotta).
  - Real quantitative colorbar on Panel C heatmap (log-scaled % of channel max; clean pale gray for <4% / <3 mAU).
  - Scientifically exact 3-category Panel D volcano plot:
      (1) Detected at ChP 237 nm (11/24),
      (2) Below 4% at 237 nm, recovered by CD-KWS 5-band fusion (12/24),
      (3) Below 4% across all 5 CD-KWS channels (P11, 1/24).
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
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D

BASE_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = BASE_DIR / "cache"
RESULTS_DIR = BASE_DIR / "results"
OUT_DIR = BASE_DIR / "figures" / "ac_style_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# ACS Analytical Chemistry Typography & Axis Defaults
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
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.8,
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

# Restrained ACS scientific palette (desaturated, colorblind-safe, print-clean)
NAVY = "#1B4965"       # GC / Licorice / primary detected
BRICK = "#B83A2D"      # ZGC / recovered by CD-KWS
TEAL = "#2A7B6F"       # P10 flavanone
OCHRE = "#C4841D"      # P01 early polar
PLUM = "#7B4B94"       # P14 chalcone
SLATE = "#8FA6BC"      # Paeonia comparison bars
CHARCOAL = "#1F1F1F"
MUTED_GRAY = "#666D74"
SUB_BG = "#F3F4F6"     # Sub-threshold heatmap cell fill


def compute_wl_cov_single(uv_json_path: Path, peaks_csv_path: Path, group_keys, target_wl: float):
    """Exact unified peak-coverage audit (>=4.0% of channel max and >=0.003 AU)."""
    uv_j = json.loads(uv_json_path.read_text(encoding="utf-8"))
    df_p = pd.read_csv(peaks_csv_path)
    w_ax = np.asarray(uv_j["wavelength_axis"], dtype=float)
    wi = int(np.argmin(np.abs(w_ax - target_wl)))
    pids = df_p["Peak_ID"].tolist()
    vals = {}
    for pid in pids:
        v0 = float(uv_j["peaks"][pid][group_keys[0]][wi])
        v1 = float(uv_j["peaks"][pid][group_keys[1]][wi])
        vals[pid] = max(v0, v1)
    ch_max = max(vals.values()) + 1e-12
    rel_pct = {pid: 100.0 * vals[pid] / ch_max for pid in pids}
    det = {pid: (vals[pid] >= 0.04 * ch_max and vals[pid] >= 0.003) for pid in pids}
    n_det = int(sum(det.values()))
    return {
        "wavelength_nm": float(w_ax[wi]),
        "n_detected": n_det,
        "pct_detected": 100.0 * n_det / len(pids),
        "rel_pct_of_chmax": rel_pct,
        "detected_flags": det,
    }


def style_open_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)


def build_fig1_ac():
    asls_d = np.load(CACHE_DIR / "licorice_real_30_asls.npz", allow_pickle=True)
    X_proc, y, t_trim, w = (
        asls_d["X_proc"],
        asls_d["y"],
        asls_d["time_axis"],
        asls_d["wave_axis"],
    )
    df_peaks = pd.read_csv(RESULTS_DIR / "peaks_uv_characterization_licorice.csv")
    uv_json = json.loads((RESULTS_DIR / "peaks_uv_spectra_licorice.json").read_text(encoding="utf-8"))
    v8 = json.loads((RESULTS_DIR / "v8_new_analyses.json").read_text(encoding="utf-8"))

    wl_lic = v8["part1_wavelength_discovery"]["licorice"]
    wl_pae = v8["part1_wavelength_discovery"]["paeonia"]
    chp237_lic = compute_wl_cov_single(
        RESULTS_DIR / "peaks_uv_spectra_licorice.json",
        RESULTS_DIR / "peaks_uv_characterization_licorice.csv",
        ("uv_GC", "uv_ZGC"),
        237.0,
    )
    chp230_pae = wl_pae["per_wavelength"]["230.0nm"]
    cdkws_waves = [223.1, 246.3, 268.4, 285.6, 376.1]

    # Exact ACS double-column print canvas
    fig = plt.figure(figsize=(7.4, 6.45))
    outer = gridspec.GridSpec(
        2, 2,
        figure=fig,
        left=0.075, right=0.975, top=0.895, bottom=0.080,
        hspace=0.34, wspace=0.28,
        height_ratios=[1.00, 1.08],
        width_ratios=[1.08, 1.00],
    )

    # =========================================================================
    # PANEL A: Representative Multiwavelength Chromatograms (4 Channels)
    # =========================================================================
    gs_A = gridspec.GridSpecFromSubplotSpec(4, 1, subplot_spec=outer[0, 0], hspace=0.14)
    chan_specs = [
        (250.6, "250.6 nm", [(15.55, "P23*", (11.5, 0.48))]),
        (275.7, "275.7 nm", [(6.26, "P10*", (8.4, 0.48))]),
        (283.1, "283.1 nm", []),
        (361.2, "361.2 nm", [(9.61, "P12*", (6.7, 0.092)), (10.32, "P14*", (12.4, 0.095))]),
    ]

    axA_list = []
    for idx_c, (wv, wl_lbl, annots) in enumerate(chan_specs):
        ax = fig.add_subplot(gs_A[idx_c])
        axA_list.append(ax)
        wi = int(np.argmin(np.abs(w - wv)))
        g0, g1 = X_proc[y == 0][:, :, wi], X_proc[y == 1][:, :, wi]
        m0, s0 = g0.mean(0), g0.std(0)
        m1, s1 = g1.mean(0), g1.std(0)

        ax.plot(t_trim, m0, color=NAVY, lw=0.85, label="GC (n = 15)")
        ax.fill_between(t_trim, np.maximum(m0 - s0, 0.0), m0 + s0, color=NAVY, alpha=0.14, lw=0)
        ax.plot(t_trim, m1, color=BRICK, lw=0.85, label="ZGC (n = 15)")
        ax.fill_between(t_trim, np.maximum(m1 - s1, 0.0), m1 + s1, color=BRICK, alpha=0.14, lw=0)

        ax.set_xlim(1.15, 18.50)
        if wv == 283.1:
            ax.set_ylim(0, 0.095)
            ax.set_yticks([0.0, 0.08])
            ax.set_yticklabels(["0", "0.08"])
            ax.annotate(
                "P01†", xy=(1.36, 0.015), xytext=(1.55, 0.068),
                fontsize=6.4, color=CHARCOAL, ha="left",
                arrowprops=dict(arrowstyle="-", lw=0.55, color=MUTED_GRAY, shrinkA=0, shrinkB=1.5),
            )
            ax.annotate(
                "P02†", xy=(1.68, 0.020), xytext=(3.15, 0.056),
                fontsize=6.4, color=CHARCOAL, ha="left",
                arrowprops=dict(arrowstyle="-", lw=0.55, color=MUTED_GRAY, shrinkA=0, shrinkB=1.5),
            )
            ax.text(
                6.55, 0.086, "truncated",
                fontsize=5.8, fontstyle="italic", color=MUTED_GRAY, ha="left", va="top",
            )
        else:
            ymax = float(max(m0.max(), m1.max()))
            ax.set_ylim(0, ymax * 1.24)
            if ymax > 0.4:
                ax.set_yticks([0.0, 0.5])
                ax.set_yticklabels(["0", "0.5"])
            else:
                ax.set_yticks([0.0, 0.1])
                ax.set_yticklabels(["0", "0.1"])
            for rt_a, txt_a, xy_txt in annots:
                ti = int(np.argmin(np.abs(t_trim - rt_a)))
                ax.annotate(
                    txt_a, xy=(rt_a, max(m0[ti], m1[ti])), xytext=xy_txt,
                    fontsize=6.5, color=CHARCOAL,
                    arrowprops=dict(arrowstyle="-", lw=0.55, color=MUTED_GRAY, shrinkA=0, shrinkB=1.5),
                )

        ax.text(
            0.985, 0.88, wl_lbl,
            transform=ax.transAxes, ha="right", va="top",
            fontsize=6.7, color="#333333",
        )
        style_open_axes(ax)
        if idx_c < 3:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel("Retention time (min)")
            ax.set_xticks([2, 6, 10, 14, 18])

    fig.text(0.018, 0.705, "Absorbance (AU)", va="center", ha="center", rotation=90, fontsize=8.2)
    axA_list[0].legend(
        loc="lower center", bbox_to_anchor=(0.50, 1.15),
        frameon=False, ncol=2, fontsize=6.9, handlelength=1.4, columnspacing=1.2,
    )

    # =========================================================================
    # PANEL B: Peak-Apex UV-Vis Spectra (220-400 nm) — Zero Overlap Layout
    # =========================================================================
    axB = fig.add_subplot(outer[0, 1])
    w_uv = np.array(uv_json["wavelength_axis"])
    w_mask = (w_uv >= 220.0) & (w_uv <= 400.0)
    w_plot = w_uv[w_mask]

    uv_specs = [
        ("P23", "P23* (251 nm)", NAVY, "uv_GC", 250.6),
        ("P10", "P10* (276 nm)", TEAL, "uv_GC", 275.7),
        ("P02", "P02† (283 nm)", BRICK, "uv_ZGC", 283.1),
        ("P01", "P01† (299 nm)", OCHRE, "uv_ZGC", 299.2),
        ("P14", "P14* (361 nm)", PLUM, "uv_GC", 361.2),
    ]
    for pid, lbl, col, ku, lmax in uv_specs:
        sp = np.array(uv_json["peaks"][pid][ku], dtype=float)[w_mask]
        sp_n = sp / (sp.max() + 1e-12)
        axB.plot(w_plot, sp_n, lw=1.25, color=col, label=lbl, zorder=3)
        idx_l = int(np.argmin(np.abs(w_plot - lmax)))
        axB.scatter([lmax], [sp_n[idx_l]], color=col, s=17, zorder=5, edgecolor="white", lw=0.45)

    # Clean reference single-wavelength dashed lines & non-overlapping labels at y=1.02
    ref_wls = [
        (237.0, "237\n(ChP)", 0.0, "center"),
        (254.0, "254", 1.2, "left"),
        (283.1, "283", 1.2, "left"),
        (360.0, "360", -1.5, "right"),
    ]
    for sw, stxt, dx, ha_align in ref_wls:
        axB.axvline(sw, color="#9AA0A6", ls="--", lw=0.65, alpha=0.72, zorder=1, ymax=0.83)
        axB.text(
            sw + dx, 1.025, stxt,
            fontsize=6.1, color="#555555", ha=ha_align, va="bottom", linespacing=0.92,
        )

    # CD-KWS 5 selected wavelengths cleanly marked along top hairline track (y=1.18)
    axB.axhline(1.18, color="#E4E7EB", lw=0.45, zorder=0)
    axB.scatter(
        cdkws_waves, [1.18] * len(cdkws_waves),
        marker="v", s=16, color=NAVY, edgecolor="none", zorder=6,
        label="CD-KWS (5λ)",
    )

    axB.set_xlim(220, 400)
    axB.set_xticks([220, 250, 280, 310, 340, 370, 400])
    axB.set_ylim(-0.03, 1.25)
    axB.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    axB.set_xlabel("Wavelength (nm)")
    axB.set_ylabel("Normalized UV absorbance")

    # Clean 2-row x 3-col frameless legend ABOVE Panel B (zero overlap with curves or 360 nm!)
    axB.legend(
        loc="lower center", bbox_to_anchor=(0.49, 1.02),
        frameon=False, fontsize=6.2, ncol=3,
        handlelength=1.15, handletextpad=0.35, columnspacing=0.65, labelspacing=0.25,
    )
    style_open_axes(axB)

    # =========================================================================
    # PANEL C: 24-Peak Quantitative Detection Heatmap + Cross-Cohort Coverage
    # =========================================================================
    gs_C = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=outer[1, 0], width_ratios=[1.26, 1.02], wspace=0.52
    )
    gs_C1 = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=gs_C[0], height_ratios=[1.0, 0.055], hspace=0.24
    )
    axC1 = fig.add_subplot(gs_C1[0])
    axC_cb = fig.add_subplot(gs_C1[1])

    pids = wl_lic["peak_ids"]
    col_specs = [
        ("237", "237\nChP"),
        ("254.0nm", "254"),
        ("283.1nm", "283"),
        ("360.0nm", "360"),
        ("CDKWS", "CD-KWS\n5λ"),
    ]
    raw_pct = np.full((len(pids), len(col_specs)), np.nan, dtype=float)
    for j, (ck, _) in enumerate(col_specs):
        for i, pid in enumerate(pids):
            if ck == "237":
                val, flag = chp237_lic["rel_pct_of_chmax"][pid], chp237_lic["detected_flags"][pid]
            elif ck == "CDKWS":
                val, flag = wl_lic["cdkws_union"]["best_rel_pct"][pid], wl_lic["cdkws_union"]["detected_flags"][pid]
            else:
                val, flag = (
                    wl_lic["per_wavelength"][ck]["rel_pct_of_chmax"][pid],
                    wl_lic["per_wavelength"][ck]["detected_flags"][pid],
                )
            if flag:
                raw_pct[i, j] = np.clip(val, 4.0, 100.0)

    cmap_ac = LinearSegmentedColormap.from_list(
        "acs_navy", ["#D6E6F2", "#7FB0D3", "#3673A3", "#1B4965", "#0E2A3D"]
    )
    cmap_ac.set_bad(color=SUB_BG)
    norm_ac = LogNorm(vmin=4.0, vmax=100.0)

    im = axC1.imshow(raw_pct, aspect="auto", cmap=cmap_ac, norm=norm_ac, interpolation="nearest")

    axC1.set_xticks(np.arange(-0.5, len(col_specs), 1), minor=True)
    axC1.set_yticks(np.arange(-0.5, len(pids), 1), minor=True)
    axC1.grid(which="minor", color="white", linestyle="-", linewidth=0.55)
    axC1.tick_params(which="minor", bottom=False, left=False)
    axC1.axvline(3.5, color="#1A1A1A", lw=1.15)

    axC1.set_xticks(np.arange(len(col_specs)))
    axC1.set_xticklabels([x[1] for x in col_specs], fontsize=6.3)
    axC1.set_yticks(np.arange(len(pids)))
    key_mark = {
        "P01": "P01†", "P02": "P02†", "P09": "P09*", "P10": "P10*",
        "P12": "P12*", "P13": "P13*", "P14": "P14*", "P17": "P17*",
        "P23": "P23*", "P24": "P24*",
    }
    axC1.set_yticklabels([key_mark.get(p, p) for p in pids], fontsize=5.3)
    axC1.tick_params(axis="y", pad=1.5, length=2.0)
    axC1.tick_params(axis="x", pad=2.0, length=2.0)

    for sp in axC1.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.65)
        sp.set_color("#333333")

    counts_top = [
        chp237_lic["n_detected"],
        wl_lic["per_wavelength"]["254.0nm"]["n_detected"],
        wl_lic["per_wavelength"]["283.1nm"]["n_detected"],
        wl_lic["per_wavelength"]["360.0nm"]["n_detected"],
        wl_lic["cdkws_union"]["n_detected"],
    ]
    for j, cnt in enumerate(counts_top):
        axC1.text(
            j, -0.95, f"{cnt}/24",
            ha="center", va="bottom",
            fontsize=6.2,
            fontweight="bold" if j == 4 else "normal",
            color=NAVY if j == 4 else "#444444",
        )

    cb = fig.colorbar(im, cax=axC_cb, orientation="horizontal")
    cb.set_ticks([4, 10, 30, 100])
    cb.set_ticklabels(["4", "10", "30", "100"])
    cb.ax.tick_params(labelsize=6.0, length=2.0, width=0.55, pad=1.5)
    cb.outline.set_linewidth(0.55)
    cb.set_label("Apex height (% max; gray = below cutoff)", fontsize=6.0, labelpad=2.0)

    # Panel C right: Clean cross-cohort coverage bars
    axC2 = fig.add_subplot(gs_C[1])
    bar_lbls = ["254 nm", "ChP\n(237/230)", "Best 1λ\n(309 ch)", "CD-KWS\n(5λ)"]
    lic_pcts = [
        wl_lic["per_wavelength"]["254.0nm"]["pct_detected"],
        chp237_lic["pct_detected"],
        wl_lic["best_any_single_wl"]["pct"],
        wl_lic["cdkws_union"]["pct_detected"],
    ]
    pae_pcts = [
        wl_pae["per_wavelength"]["254.0nm"]["pct_detected"],
        chp230_pae["pct_detected"],
        wl_pae["best_any_single_wl"]["pct"],
        wl_pae["cdkws_union"]["pct_detected"],
    ]
    yc2 = np.arange(len(bar_lbls))
    hb = 0.34
    axC2.barh(yc2 + hb / 2, lic_pcts, height=hb, color=NAVY, edgecolor="none", label="Licorice (24)")
    axC2.barh(yc2 - hb / 2, pae_pcts, height=hb, color=SLATE, edgecolor="none", label="Paeonia (16)")

    for yi, lv, pv in zip(yc2, lic_pcts, pae_pcts):
        axC2.text(
            lv + 2.0, yi + hb / 2, f"{lv:.1f}%",
            va="center", ha="left", fontsize=6.0,
            fontweight="bold" if yi == 3 else "normal", color=NAVY,
        )
        axC2.text(
            pv + 2.0, yi - hb / 2, f"{pv:.1f}%",
            va="center", ha="left", fontsize=6.0, color="#4A5D70",
        )

    axC2.set_yticks(yc2)
    axC2.set_yticklabels(bar_lbls, fontsize=6.3)
    axC2.set_xlim(0, 128)
    axC2.set_xticks([0, 25, 50, 75, 100])
    axC2.set_xlabel("Peak coverage (%)")
    axC2.legend(
        loc="lower center", bbox_to_anchor=(0.42, 1.02),
        frameon=False, fontsize=6.2, ncol=1, handlelength=1.1, labelspacing=0.18,
    )
    style_open_axes(axC2)

    # =========================================================================
    # PANEL D: Scientifically Exact 3-Category Volcano Plot (11 + 12 + 1 = 24)
    # =========================================================================
    axD = fig.add_subplot(outer[1, 1])
    neglogq = -np.log10(np.clip(df_peaks["FDR_q"].values, 1e-15, 1.0))
    det_237 = chp237_lic["detected_flags"]
    det_5wl = wl_lic["cdkws_union"]["detected_flags"]

    for i, row in df_peaks.iterrows():
        pid = row["Peak_ID"]
        x_val = float(row["Log2FC"])
        y_val = float(neglogq[i])
        if det_237[pid]:
            axD.scatter(
                x_val, y_val, s=26, color=NAVY, marker="o",
                edgecolor="white", lw=0.45, alpha=0.92, zorder=4,
            )
        elif det_5wl[pid]:
            axD.scatter(
                x_val, y_val, s=30, color=BRICK, marker="^",
                edgecolor="white", lw=0.45, alpha=0.94, zorder=6,
            )
        else:
            axD.scatter(
                x_val, y_val, s=27, facecolors="white", edgecolors="#444444",
                marker="s", lw=0.95, zorder=7,
            )

    axD.axvline(0.0, color="#8C9298", lw=0.65, ls="--", zorder=1)
    axD.axhline(-np.log10(0.01), color="#8C9298", lw=0.65, ls=":", zorder=1)
    axD.text(4.55, 2.12, r"FDR $q$ = 0.01", fontsize=6.3, color=MUTED_GRAY, ha="right", va="bottom")

    # Non-crossing, clean annotations separating the upper-left cluster cleanly
    ann_d = {
        "P02": ("P02†", (-0.42, -1.25), "right"),
        "P01": ("P01†", (0.38, 0.85), "left"),
        "P13": ("P13*", (-0.75, 0.45), "right"),
        "P23": ("P23*", (-0.95, -0.05), "right"),
        "P12": ("P12*", (0.95, 0.88), "left"),
        "P14": ("P14*", (0.98, 0.15), "left"),
        "P10": ("P10*", (0.92, -0.95), "left"),
        "P11": ("P11", (-0.88, -0.15), "right"),
        "P24": ("P24*", (-0.82, 0.45), "right"),
    }
    for i, row in df_peaks.iterrows():
        pid = row["Peak_ID"]
        if pid in ann_d:
            txt, (dx, dy), ha_a = ann_d[pid]
            x0, y0 = float(row["Log2FC"]), float(neglogq[i])
            axD.annotate(
                txt, xy=(x0, y0), xytext=(x0 + dx, y0 + dy),
                fontsize=6.5, color=CHARCOAL, ha=ha_a, va="center",
                arrowprops=dict(arrowstyle="-", lw=0.52, color=MUTED_GRAY, shrinkA=0, shrinkB=2.4),
            )

    leg_d = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=NAVY, ms=4.8,
               label="Detected at 237 nm (11/24)"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor=BRICK, ms=5.2,
               label="Recovered by CD-KWS (12/24)"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="white",
               markeredgecolor="#444444", markeredgewidth=0.95, ms=4.6,
               label="Below 4% in all 5λ (P11, 1/24)"),
    ]
    axD.legend(
        handles=leg_d, loc="lower right", bbox_to_anchor=(1.01, 0.19),
        frameon=False, fontsize=6.3, handletextpad=0.35, labelspacing=0.30,
    )
    axD.set_xlabel(r"$\log_{2}$(ZGC / GC fold change)")
    axD.set_ylabel(r"$-\log_{10}$(FDR $q$-value)")
    axD.set_xlim(-2.45, 4.65)
    axD.set_xticks([-2, -1, 0, 1, 2, 3, 4])
    axD.set_ylim(0.8, 11.6)
    axD.set_yticks([2, 4, 6, 8, 10])
    style_open_axes(axD)

    # =========================================================================
    # EXACT FIGURE-COORDINATE ALIGNMENT OF PANEL LABELS (A/B & C/D aligned!)
    # =========================================================================
    fig.text(0.015, 0.945, "A", fontsize=10.5, fontweight="bold", color="#111111", va="top", ha="left")
    fig.text(0.510, 0.945, "B", fontsize=10.5, fontweight="bold", color="#111111", va="top", ha="left")
    fig.text(0.015, 0.478, "C", fontsize=10.5, fontweight="bold", color="#111111", va="top", ha="left")
    fig.text(0.510, 0.478, "D", fontsize=10.5, fontweight="bold", color="#111111", va="top", ha="left")

    png_600 = OUT_DIR / "Fig1_AC_Multiwavelength_Coverage.png"
    pdf_vec = OUT_DIR / "Fig1_AC_Multiwavelength_Coverage.pdf"
    png_prv = OUT_DIR / "Fig1_AC_Multiwavelength_Coverage_preview.png"

    fig.savefig(png_600, dpi=600, facecolor="white")
    fig.savefig(pdf_vec, facecolor="white")
    fig.savefig(png_prv, dpi=250, facecolor="white")
    plt.close(fig)

    print(f"Saved polished AC Fig 1:\n  {png_600}\n  {pdf_vec}\n  {png_prv}")


if __name__ == "__main__":
    build_fig1_ac()
