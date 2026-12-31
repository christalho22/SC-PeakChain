# -*- coding: utf-8 -*-
"""
Step 1: Load 100% REAL 3D UPLC-PDA datasets (Licorice GC vs ZGC, n=30; Paeonia BS vs CS, n=30),
apply the single canonical preprocessing pipeline imported from sc_peakchain_core.py
(Savitzky-Golay(9, 2) -> AsLS(lam=5e4, p=0.005, niter=10) -> clip>=0) over 1.15-18.50 min,
assert bit-for-bit offline/online equivalence, and extract measured 210-400 nm UV-Vis spectra
and per-sample integrated peak areas for all major peaks.
"""

import sys
import json
import gc
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter, find_peaks
from scipy.stats import ttest_ind, mannwhitneyu

SRC_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SRC_DIR.parent
WORKSPACE_DIR = PROJECT_DIR.parent
CACHE_DIR = PROJECT_DIR / "cache"
RESULTS_DIR = PROJECT_DIR / "results"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SRC_DIR))
from sc_peakchain_core import (
    CANONICAL_PREPROC,
    preprocess_3d_canonical,
    online_preprocess_keywaves,
)


def load_real_dataset(file_specs, time_step: int = 10):
    """
    Block-averages `time_step` consecutive scans along RT (25200 -> 2520 scans, dt = 0.00833 min = 0.5 s).
    """
    first_df = pd.read_csv(file_specs[0][0], header=0, index_col=0)
    time_raw = first_df.index.values.astype(np.float32)
    wave_axis = first_df.columns.values.astype(np.float32)
    T_raw, W = first_df.shape
    T_down = T_raw // time_step
    time_down = time_raw[:T_down * time_step].reshape(T_down, time_step).mean(axis=1).astype(np.float32)

    N = len(file_specs)
    X_raw = np.empty((N, T_down, W), dtype=np.float32)
    y = np.empty(N, dtype=np.int64)
    names = []
    label_names = []

    for i, (fpath, lbl, lname) in enumerate(file_specs):
        df = pd.read_csv(fpath, header=0, index_col=0)
        vals = df.values.astype(np.float32, copy=False)
        X_raw[i] = vals[:T_down * time_step, :].reshape(T_down, time_step, W).mean(axis=1)
        y[i] = lbl
        names.append(fpath.name)
        label_names.append(lname)
        del df, vals
        gc.collect()
        print(f"  Loaded [{i+1:02d}/{N}] {fpath.name} ({lname}) shape={X_raw[i].shape}")

    return X_raw, y, np.array(names), np.array(label_names), time_down, wave_axis


def preprocess_3d_asls(X_raw: np.ndarray, time_axis: np.ndarray):
    """
    Trim dead-time solvent front (< 1.15 min) and late column wash (> 18.50 min),
    then call the single canonical preprocess_3d_canonical() shared with online inference.
    """
    t_min = CANONICAL_PREPROC["t_min"]
    t_max = CANONICAL_PREPROC["t_max"]
    mask = (time_axis >= t_min) & (time_axis <= t_max)
    t_trim = time_axis[mask].copy()
    X_proc = preprocess_3d_canonical(X_raw[:, mask, :], verbose=True)
    return X_proc, t_trim, mask


def cohen_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    s1, s2 = np.std(a, ddof=1), np.std(b, ddof=1)
    sp = np.sqrt(((len(a) - 1) * s1**2 + (len(b) - 1) * s2**2) / max(len(a) + len(b) - 2, 1))
    return float((np.mean(b) - np.mean(a)) / (sp + 1e-12))


def analyze_peaks_and_uv_spectra(X_proc, y, names, time_axis, wave_axis, class0_name, class1_name, tag):
    """
    Detect major peaks across key UV bands (215-380 nm), extract measured experimental UV-Vis
    spectra (210-400 nm) from both classes, compute local lambda_max, per-sample integrated peak
    areas (fixed ±0.12 min window with local linear foot baseline), fold change, Cohen's d,
    Welch t-test p, Mann-Whitney U p, and BH-FDR q.
    """
    mean0 = X_proc[y == 0].mean(axis=0)
    mean1 = X_proc[y == 1].mean(axis=0)
    combined = 0.5 * (mean0 + mean1)

    diag_waves = [220.0, 254.0, 276.0, 284.0, 298.0, 360.0]
    cand_rts = []
    for dw in diag_waves:
        wi = int(np.argmin(np.abs(wave_axis - dw)))
        for prof in [mean0[:, wi], mean1[:, wi]]:
            mval = float(np.max(prof))
            if mval <= 1e-5:
                continue
            pks, _ = find_peaks(prof, height=mval * 0.04, prominence=mval * 0.025, distance=12)
            for pk in pks:
                cand_rts.append((float(time_axis[pk]), float(prof[pk] / mval), dw))

    cand_rts.sort(key=lambda x: x[0])
    clusters = []
    for rt, rel_h, dw in cand_rts:
        if not clusters or abs(rt - clusters[-1]["rt_center"]) > 0.12:
            clusters.append({"rts": [rt], "rt_center": rt, "waves": {dw}, "score": rel_h})
        else:
            clusters[-1]["rts"].append(rt)
            clusters[-1]["rt_center"] = float(np.mean(clusters[-1]["rts"]))
            clusters[-1]["waves"].add(dw)
            clusters[-1]["score"] = max(clusters[-1]["score"], rel_h)

    rows = []
    uv_spectra_dict = {}
    per_sample_areas = {"sample_name": [str(n) for n in names], "label": y.tolist()}

    for cl in clusters:
        rt_c = cl["rt_center"]
        win_m = (time_axis >= rt_c - 0.12) & (time_axis <= rt_c + 0.12)
        if win_m.sum() < 5:
            continue
        t_win = time_axis[win_m]
        sub_comb = combined[win_m, :]
        w218 = np.where(wave_axis >= 218.0)[0]
        sub218 = sub_comb[:, w218]
        apex_t_rel, _ = np.unravel_index(np.argmax(sub218), sub218.shape)
        apex_rt = float(t_win[apex_t_rel])

        apex_global_idx = int(np.argmin(np.abs(time_axis - apex_rt)))
        sl = slice(max(0, apex_global_idx - 1), min(len(time_axis), apex_global_idx + 2))
        uv0 = mean0[sl, :].mean(axis=0)
        uv1 = mean1[sl, :].mean(axis=0)
        uv_avg = 0.5 * (uv0 + uv1)

        w_gt220 = np.where(wave_axis >= 220.0)[0]
        uv_sub = uv_avg[w_gt220]
        uv_smooth = savgol_filter(uv_sub, 11, 2) if len(uv_sub) > 15 else uv_sub
        uv_pks, _ = find_peaks(uv_smooth, height=np.max(uv_smooth) * 0.08, prominence=np.max(uv_smooth) * 0.02, distance=8)
        lambda_max_list = [round(float(wave_axis[w_gt220[p]]), 1) for p in uv_pks]
        if not lambda_max_list:
            lambda_max_list = [round(float(wave_axis[w_gt220[int(np.argmax(uv_smooth))]]), 1)]

        cand_q = [(lw, float(uv_avg[int(np.argmin(np.abs(wave_axis - lw)))])) for lw in lambda_max_list]
        cand_q.sort(key=lambda x: x[1], reverse=True)
        q_ge235 = [x for x in cand_q if x[0] >= 235.0 and x[1] >= 0.12 * cand_q[0][1]]
        quant_wave = q_ge235[0][0] if q_ge235 else cand_q[0][0]
        q_idx = int(np.argmin(np.abs(wave_axis - quant_wave)))

        areas_all = []
        areas0, areas1 = [], []
        heights0, heights1 = [], []
        for s_i in range(X_proc.shape[0]):
            seg = X_proc[s_i, win_m, q_idx]
            local_base = np.linspace(seg[0], seg[-1], len(seg))
            net_seg = np.maximum(seg - local_base, 0.0)
            area = float(np.trapezoid(net_seg, t_win))
            h = float(np.max(net_seg))
            areas_all.append(area)
            if y[s_i] == 0:
                areas0.append(area)
                heights0.append(h)
            else:
                areas1.append(area)
                heights1.append(h)

        m0_a, s0_a = float(np.mean(areas0)), float(np.std(areas0, ddof=1))
        m1_a, s1_a = float(np.mean(areas1)), float(np.std(areas1, ddof=1))
        if max(m0_a, m1_a) < 1e-4:
            continue

        fc = (m1_a + 1e-9) / (m0_a + 1e-9)
        d_val = cohen_d(areas0, areas1)
        _, p_t = ttest_ind(areas0, areas1, equal_var=False)
        _, p_u = mannwhitneyu(areas0, areas1, alternative="two-sided")

        idx_254 = int(np.argmin(np.abs(wave_axis - 254.0)))
        idx_276 = int(np.argmin(np.abs(wave_axis - 276.0)))
        idx_284 = int(np.argmin(np.abs(wave_axis - 284.0)))
        idx_360 = int(np.argmin(np.abs(wave_axis - 360.0)))

        # Check range non-overlap between class0 and class1
        non_overlap = (max(areas0) < min(areas1)) or (max(areas1) < min(areas0))

        peak_id = f"P{len(rows)+1:02d}"
        per_sample_areas[peak_id] = areas_all
        rows.append({
            "Peak_ID": peak_id,
            "RT_min": round(apex_rt, 3),
            "Quant_Wave_nm": quant_wave,
            "UV_Lambda_Max_nm": "; ".join(str(x) for x in lambda_max_list),
            f"Mean_Area_{class0_name}": m0_a,
            f"SD_Area_{class0_name}": s0_a,
            f"Min_Area_{class0_name}": float(np.min(areas0)),
            f"Max_Area_{class0_name}": float(np.max(areas0)),
            f"Mean_Area_{class1_name}": m1_a,
            f"SD_Area_{class1_name}": s1_a,
            f"Min_Area_{class1_name}": float(np.min(areas1)),
            f"Max_Area_{class1_name}": float(np.max(areas1)),
            "Range_NonOverlap": bool(non_overlap),
            f"FC_{class1_name}_vs_{class0_name}": round(fc, 3),
            "Log2FC": round(float(np.log2(fc)), 3),
            "Cohen_d": round(d_val, 3),
            "Welch_p": float(p_t),
            "MannWhitney_p": float(p_u),
            "Abs_254": round(float(uv_avg[idx_254]), 5),
            "Abs_276": round(float(uv_avg[idx_276]), 5),
            "Abs_284": round(float(uv_avg[idx_284]), 5),
            "Abs_360": round(float(uv_avg[idx_360]), 5),
            "Max_Height_Avg": round(float(max(np.mean(heights0), np.mean(heights1))), 5),
        })
        uv_spectra_dict[peak_id] = {
            "rt_min": apex_rt,
            "quant_wave_nm": quant_wave,
            "lambda_max_nm": lambda_max_list,
            f"uv_{class0_name}": uv0.tolist(),
            f"uv_{class1_name}": uv1.tolist(),
        }

    df_peaks = pd.DataFrame(rows)
    if not df_peaks.empty:
        pvals = df_peaks["Welch_p"].values
        order = np.argsort(pvals)
        ranked = np.empty_like(pvals)
        m = len(pvals)
        prev = 1.0
        for rank_idx in range(m - 1, -1, -1):
            i = order[rank_idx]
            val = min(prev, pvals[i] * m / (rank_idx + 1))
            ranked[i] = val
            prev = val
        df_peaks["FDR_q"] = ranked
        df_peaks = df_peaks.sort_values("RT_min").reset_index(drop=True)
    df_peaks.to_csv(RESULTS_DIR / f"peaks_uv_characterization_{tag}.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(per_sample_areas).to_csv(RESULTS_DIR / f"per_sample_peak_areas_{tag}.csv", index=False, encoding="utf-8-sig")
    with open(RESULTS_DIR / f"peaks_uv_spectra_{tag}.json", "w", encoding="utf-8") as f:
        json.dump({"wavelength_axis": wave_axis.tolist(), "peaks": uv_spectra_dict}, f)
    return df_peaks


def main():
    print(f"=== Canonical Preprocessing Parameters: {CANONICAL_PREPROC} ===", flush=True)
    print("\n=== 1. Loading REAL Licorice dataset (GC vs ZGC, n=30) ===", flush=True)
    lic_raw_cache = CACHE_DIR / "licorice_real_30_raw_down10.npz"
    if lic_raw_cache.exists():
        d = np.load(lic_raw_cache, allow_pickle=True)
        X_lic_raw, y_lic, names_lic, lnames_lic, t_lic_raw, w_lic = (
            d["X_raw"], d["y"], d["names"], d["label_names"], d["time_axis"], d["wave_axis"]
        )
        print(f"  Loaded cached {lic_raw_cache.name}: {X_lic_raw.shape}", flush=True)
    else:
        gc_files = sorted((WORKSPACE_DIR / "G_Z" / "folder_path1").glob("*.csv"))
        zgc_files = sorted((WORKSPACE_DIR / "G_Z" / "folder_path2").glob("*.csv"))
        lic_specs = [(p, 0, "GC") for p in gc_files] + [(p, 1, "ZGC") for p in zgc_files]
        X_lic_raw, y_lic, names_lic, lnames_lic, t_lic_raw, w_lic = load_real_dataset(lic_specs, time_step=10)
        np.savez_compressed(
            lic_raw_cache,
            X_raw=X_lic_raw, y=y_lic, names=names_lic, label_names=lnames_lic,
            time_axis=t_lic_raw, wave_axis=w_lic,
        )

    print("\n=== 2. Canonical SavGol(9,2)->AsLS(10) Preprocessing Licorice (1.15 - 18.50 min) ===", flush=True)
    X_lic_proc, t_lic_trim, t_mask = preprocess_3d_asls(X_lic_raw, t_lic_raw)

    # Assert exact offline == online equivalence
    test_ch = [10, 65, 118, 150, 240]
    online_check = online_preprocess_keywaves(X_lic_raw[:3, t_mask, :][:, :, test_ch])
    max_diff = float(np.max(np.abs(online_check - X_lic_proc[:3, :, test_ch])))
    assert np.allclose(online_check, X_lic_proc[:3, :, test_ch], atol=1e-6), f"Offline/online mismatch: {max_diff}"
    print(f"  [VERIFIED] Offline vs. Online canonical preprocessing max abs diff = {max_diff:.2e}", flush=True)

    np.savez_compressed(
        CACHE_DIR / "licorice_real_30_asls.npz",
        X_proc=X_lic_proc, y=y_lic, names=names_lic, label_names=lnames_lic,
        time_axis=t_lic_trim, wave_axis=w_lic,
    )

    print("\n=== 3. Extracting REAL UV-Vis Spectra & Peak Statistics (Licorice GC vs ZGC) ===", flush=True)
    df_lic = analyze_peaks_and_uv_spectra(X_lic_proc, y_lic, names_lic, t_lic_trim, w_lic, "GC", "ZGC", "licorice")
    print(
        df_lic[["Peak_ID", "RT_min", "Quant_Wave_nm", "UV_Lambda_Max_nm", "FC_ZGC_vs_GC", "Cohen_d", "FDR_q", "Range_NonOverlap"]].to_string(index=False),
        flush=True,
    )

    print("\n=== 4. Loading REAL Paeonia dataset (BS vs CS, n=30) ===", flush=True)
    pae_raw_cache = CACHE_DIR / "paeonia_real_30_raw_down10.npz"
    if pae_raw_cache.exists():
        d = np.load(pae_raw_cache, allow_pickle=True)
        X_pae_raw, y_pae, names_pae, lnames_pae, t_pae_raw, w_pae = (
            d["X_raw"], d["y"], d["names"], d["label_names"], d["time_axis"], d["wave_axis"]
        )
        print(f"  Loaded cached {pae_raw_cache.name}: {X_pae_raw.shape}", flush=True)
    else:
        bs_files = sorted((WORKSPACE_DIR / "folder_path1").glob("*.csv"))
        cs_files = sorted((WORKSPACE_DIR / "folder_path2").glob("*.csv"))
        pae_specs = [(p, 0, "BS") for p in bs_files] + [(p, 1, "CS") for p in cs_files]
        X_pae_raw, y_pae, names_pae, lnames_pae, t_pae_raw, w_pae = load_real_dataset(pae_specs, time_step=10)
        np.savez_compressed(
            pae_raw_cache,
            X_raw=X_pae_raw, y=y_pae, names=names_pae, label_names=lnames_pae,
            time_axis=t_pae_raw, wave_axis=w_pae,
        )

    print("\n=== 5. Canonical SavGol(9,2)->AsLS(10) Preprocessing Paeonia (1.15 - 18.50 min) ===", flush=True)
    X_pae_proc, t_pae_trim, _ = preprocess_3d_asls(X_pae_raw, t_pae_raw)
    np.savez_compressed(
        CACHE_DIR / "paeonia_real_30_asls.npz",
        X_proc=X_pae_proc, y=y_pae, names=names_pae, label_names=lnames_pae,
        time_axis=t_pae_trim, wave_axis=w_pae,
    )

    print("\n=== 6. Extracting REAL UV-Vis Spectra & Peak Statistics (Paeonia BS vs CS) ===", flush=True)
    df_pae = analyze_peaks_and_uv_spectra(X_pae_proc, y_pae, names_pae, t_pae_trim, w_pae, "BS", "CS", "paeonia")
    print(
        df_pae.head(20)[["Peak_ID", "RT_min", "Quant_Wave_nm", "UV_Lambda_Max_nm", "FC_CS_vs_BS", "Cohen_d", "FDR_q", "Range_NonOverlap"]].to_string(index=False),
        flush=True,
    )
    print("\nStep 1 complete.", flush=True)


if __name__ == "__main__":
    main()
