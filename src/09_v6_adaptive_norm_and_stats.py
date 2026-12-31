# -*- coding: utf-8 -*-
"""
Step 9 (v6 — Fair Adaptive Peak-Matching Baselines, Total-Response Normalization,
All-8 MSI-L1 Longitudinal Tracking, and Lot-Clustered + Lot-Disjoint Statistics):

Memory-efficient (< 600 MB peak RAM) & 100% portable production script covering:
  1. Landmark-guided adaptive peak matching across all 154 clean runs, tracking ALL 8
     MSI Level 1 authentic standards (P09, P10, P12, P13, P14, P17, P23, P24) + P01/P02
     across Winter (Grid A), Spring (Grid B), Summer (Grid C), and ~2.5x March folders.
  2. Fair traditional adaptive baselines: Adaptive Single-Peak P02, Adaptive Peak-Ratio
     P02/P23, Adaptive 24/22-Peak Area + L2 LR (Unnormalized & Total-Area Normalized).
  3. Total-Response Normalized vs. Unnormalized comparison for the equal-parameter (~50k)
     three-tier suite (NodeOnly_50k, NodeEdge_50k, LocalGNN_T01_50k, FullGNN_50k) +
     normalized PLS-DA (5w) and RT-Aligned 1D-CNN on Full RT window (1.15-18.50 min) and
     Early-Marker-Excluded (RT >= 2.00 min) across all n = 124 external re-preparations.
  4. Unified non-selective paired statistics: effect size + 95% bootstrap CI, run-level
     paired bootstrap p (B=10,000), exact two-sided McNemar p (a:b), and 30-lot-clustered
     bootstrap CI & p accounting for repeated preparations of the 30 commercial herb lots.
  5. Three-epoch bidirectional (6-pair) & Leave-One-Epoch-Out (3-LOEO) transfers for
     adaptive traditional baselines and total-response normalized models.
  6. Strict 5-fold Lot-Disjoint Cross-Date validation (train on 24 lots from Spring
     2022.04.12 -> test ONLY on the 6 unseen lots re-prepared across all other dates).
"""

import gc
import sys
import json
import time
import warnings
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import StratifiedKFold

import torch

warnings.filterwarnings("ignore")

SRC_DIR = Path(__file__).resolve().parent
BASE_DIR = SRC_DIR.parent
CACHE_DIR = BASE_DIR / "cache"
RESULTS_DIR = BASE_DIR / "results"
sys.path.insert(0, str(SRC_DIR))

from sc_peakchain_core import (
    set_global_seed,
    align_chromatograms_xcorr,
    build_sc_peakchain_graph,
)

_spec2 = importlib.util.spec_from_file_location("mod02", str(SRC_DIR / "02_3d_advantage_and_keywave_benchmark.py"))
_mod02 = importlib.util.module_from_spec(_spec2); _spec2.loader.exec_module(_mod02)
select_chromophore_diverse_wavelengths = _mod02.select_chromophore_diverse_wavelengths

_spec3 = importlib.util.spec_from_file_location("mod03", str(SRC_DIR / "03_sc_peakchain_gnn_and_benchmarks.py"))
_mod03 = importlib.util.module_from_spec(_spec3); _spec3.loader.exec_module(_mod03)
balance_channels = _mod03.balance_channels
in_fold_train_mixup_only = _mod03.in_fold_train_mixup_only
fit_torch_baseline = _mod03.fit_torch_baseline

_spec8 = importlib.util.spec_from_file_location("mod08", str(SRC_DIR / "08_longitudinal_6month_validation.py"))
_mod08 = importlib.util.module_from_spec(_spec8); _spec8.loader.exec_module(_mod08)
filter_graph_edges = _mod08.filter_graph_edges
fit_graph_model = _mod08.fit_graph_model
predict_graph_probs = _mod08.predict_graph_probs
_1d_probs = _mod08._1d_probs
eval_metrics = _mod08.eval_metrics


SEEDS = [42, 43, 44, 45, 46]

STD_META = {
    "P01": ("Putative polar furanic (L2/3)", "Polar thermal (tentative)"),
    "P02": ("Putative 5-HMF (L2/3)", "Polar thermal (tentative)"),
    "P09": ("Liquiritin apioside*", "Flavanone glycoside (L1)"),
    "P10": ("Liquiritin*", "Flavanone glycoside (L1)"),
    "P12": ("Isoliquiritin apioside*", "Chalcone glycoside (L1)"),
    "P13": ("Ononin*", "Isoflavone glycoside (L1)"),
    "P14": ("Isoliquiritin*", "Chalcone glycoside (L1)"),
    "P17": ("Liquiritigenin*", "Flavanone aglycone (L1)"),
    "P23": ("Glycyrrhizic acid*", "Triterpenoid saponin (L1)"),
    "P24": ("Glycycoumarin*", "Coumarin (L1)"),
}


def trapz_compat(y_arr, dx):
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y_arr, dx=dx))
    return float(np.trapz(y_arr, dx=dx))


def fit_landmark_references(X_tr, y_tr, peaks_df, t_ax):
    ref_uv = {}
    for _, r in peaks_df.iterrows():
        pid = r["Peak_ID"]
        rt0 = float(r["RT_min"])
        ti = int(np.argmin(np.abs(t_ax - rt0)))
        sub = X_tr[y_tr == (1 if pid in ("P01", "P02") else 0)]
        uv = sub[:, max(0, ti - 1):min(len(t_ax), ti + 2), :].mean(axis=(0, 1))
        ref_uv[pid] = uv / (np.linalg.norm(uv) + 1e-12)
    return ref_uv


def _locate_peak_in_window(Xi, lam0, uv0, t_ax, w_ax, t_lo, t_hi, hw=0.12, uv_power=3.0):
    wi = int(np.argmin(np.abs(w_ax - lam0)))
    trc = Xi[:, wi]
    dt = float(t_ax[1] - t_ax[0])
    sm = np.where((t_ax >= max(float(t_ax[0]), t_lo)) & (t_ax <= min(float(t_ax[-1]), t_hi)))[0]
    if len(sm) == 0:
        return float(0.5 * (t_lo + t_hi)), 0.0, 0.0, 0.0
    sub_uv = Xi[sm, :]
    norms = np.linalg.norm(sub_uv, axis=1) + 1e-12
    cos = np.clip((sub_uv @ uv0) / norms, 0.0, 1.0)
    score = trc[sm] * (cos ** uv_power)
    best_idx = sm[int(np.argmax(score))]
    rt_ad = float(t_ax[best_idx])
    h_ad = float(trc[best_idx])
    half_h = 0.5 * h_ad
    l_i = best_idx
    while l_i > 0 and trc[l_i] > half_h and (best_idx - l_i) < 40:
        l_i -= 1
    r_i = best_idx
    while r_i < len(trc) - 1 and trc[r_i] > half_h and (r_i - best_idx) < 40:
        r_i += 1
    fwhm = float((r_i - l_i) * dt)
    am = (t_ax >= rt_ad - hw) & (t_ax <= rt_ad + hw)
    ya = trc[am]
    if len(ya) >= 3:
        chord_a = np.linspace(ya[0], ya[-1], len(ya))
        area_ad = trapz_compat(np.maximum(ya - chord_a, 0.0), dx=dt)
    else:
        area_ad = 0.0
    return rt_ad, h_ad, area_ad, fwhm


def extract_landmark_adaptive_table(X_mat, peaks_df, ref_uv, t_ax, w_ax, include_early_landmark=True, hw=0.12):
    N = len(X_mat)
    P = len(peaks_df)
    dt = float(t_ax[1] - t_ax[0])
    A_fix = np.zeros((N, P), dtype=np.float64)
    A_adp = np.zeros((N, P), dtype=np.float64)
    H_adp = np.zeros((N, P), dtype=np.float64)
    RT_adp = np.zeros((N, P), dtype=np.float64)
    FWHM_adp = np.zeros((N, P), dtype=np.float64)

    p_map = {r["Peak_ID"]: (idx, float(r["RT_min"]), float(r["Lambda_nm"])) for idx, (_, r) in enumerate(peaks_df.iterrows())}
    anchor_specs = [
        ("P10", -0.25, +0.65),
        ("P14", -0.25, +0.75),
        ("P23", -0.25, +0.55),
        ("P24", -0.25, +0.55),
    ]

    for i in range(N):
        Xi = X_mat[i]
        for p_i, (_, r) in enumerate(peaks_df.iterrows()):
            rt0, lam0 = float(r["RT_min"]), float(r["Lambda_nm"])
            wi = int(np.argmin(np.abs(w_ax - lam0)))
            fm = (t_ax >= rt0 - hw) & (t_ax <= rt0 + hw)
            yf = Xi[fm, wi]
            if len(yf) >= 3:
                chord_f = np.linspace(yf[0], yf[-1], len(yf))
                A_fix[i, p_i] = trapz_compat(np.maximum(yf - chord_f, 0.0), dx=dt)

        lm_t = [1.15]
        lm_drt = [0.0]
        if include_early_landmark:
            _, rt_p01, lam_p01 = p_map["P01"]
            rt_f, _, _, _ = _locate_peak_in_window(Xi, lam_p01, ref_uv["P01"], t_ax, w_ax, rt_p01 - 0.12, rt_p01 + 0.15, hw=hw)
            lm_t.append(rt_p01)
            lm_drt.append(rt_f - rt_p01)
        for apid, lo, hi in anchor_specs:
            _, rt_a, lam_a = p_map[apid]
            rt_f, _, _, _ = _locate_peak_in_window(Xi, lam_a, ref_uv[apid], t_ax, w_ax, rt_a + lo, rt_a + hi, hw=hw)
            lm_t.append(rt_a)
            lm_drt.append(rt_f - rt_a)
        lm_t.append(18.50)
        lm_drt.append(lm_drt[-1])

        for p_i, (_, r) in enumerate(peaks_df.iterrows()):
            pid = r["Peak_ID"]
            rt0, lam0 = float(r["RT_min"]), float(r["Lambda_nm"])
            pred_drt = float(np.interp(rt0, lm_t, lm_drt))
            rt_pred = rt0 + pred_drt
            rad = 0.075 if pid in ("P08", "P09", "P10") else (0.10 if pid in ("P01", "P02") else (0.22 if pid == "P12" else 0.14))
            rt_ad, h_ad, a_ad, fw = _locate_peak_in_window(
                Xi, lam0, ref_uv[pid], t_ax, w_ax, rt_pred - rad, rt_pred + rad, hw=hw, uv_power=2.0
            )
            RT_adp[i, p_i] = rt_ad
            H_adp[i, p_i] = h_ad
            A_adp[i, p_i] = a_ad
            FWHM_adp[i, p_i] = fw

    return A_fix, A_adp, H_adp, RT_adp, FWHM_adp


def normalize_3d_per_sample(X_kw):
    norms = np.sqrt(np.mean(X_kw.astype(np.float64) ** 2, axis=(1, 2), keepdims=True)) + 1e-6
    return (X_kw / norms).astype(np.float32)


def _vec_bal_acc_and_f1(yt_2d, yp_2d):
    tp = ((yt_2d == 1) & (yp_2d == 1)).sum(axis=1).astype(np.float64)
    tn = ((yt_2d == 0) & (yp_2d == 0)).sum(axis=1).astype(np.float64)
    fp = ((yt_2d == 0) & (yp_2d == 1)).sum(axis=1).astype(np.float64)
    fn = ((yt_2d == 1) & (yp_2d == 0)).sum(axis=1).astype(np.float64)
    pos = tp + fn
    neg = tn + fp
    valid = (pos > 0) & (neg > 0)
    ba = 0.5 * (tp / np.maximum(pos, 1.0) + tn / np.maximum(neg, 1.0))
    f1_1 = (2.0 * tp) / np.maximum(2.0 * tp + fp + fn, 1.0)
    f1_0 = (2.0 * tn) / np.maximum(2.0 * tn + fn + fp, 1.0)
    mf1 = 0.5 * (f1_1 + f1_0)
    return ba[valid], mf1[valid]


def paired_unified_stats(y_true, pred_a, pred_b, lot_ids=None, B=10000, seed=2026):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true, dtype=np.int64)
    pred_a = np.asarray(pred_a, dtype=np.int64)
    pred_b = np.asarray(pred_b, dtype=np.int64)
    n = len(y_true)
    d_ba = float(balanced_accuracy_score(y_true, pred_a) - balanced_accuracy_score(y_true, pred_b))
    d_f1 = float(f1_score(y_true, pred_a, average="macro", zero_division=0) - f1_score(y_true, pred_b, average="macro", zero_division=0))
    c_a = (pred_a == y_true)
    c_b = (pred_b == y_true)
    a_only = int((c_a & (~c_b)).sum())
    b_only = int(((~c_a) & c_b).sum())
    mc_p = float(binomtest(min(a_only, b_only), a_only + b_only, 0.5).pvalue) if (a_only + b_only) > 0 else 1.0

    # Vectorized run-level paired bootstrap (B = 10,000; ~20 ms!)
    idx_boot = rng.integers(0, n, size=(B, n))
    yt_b = y_true[idx_boot]
    ba_a, f1_a = _vec_bal_acc_and_f1(yt_b, pred_a[idx_boot])
    ba_b, f1_b = _vec_bal_acc_and_f1(yt_b, pred_b[idx_boot])
    dba_r = ba_a - ba_b
    df1_r = f1_a - f1_b
    p_ba = max(min(float(2.0 * min((dba_r <= 0).mean(), (dba_r >= 0).mean())), 1.0), 2.0 / (len(dba_r) + 1))
    p_f1 = max(min(float(2.0 * min((df1_r <= 0).mean(), (df1_r >= 0).mean())), 1.0), 2.0 / (len(df1_r) + 1))

    res = {
        "delta_bal_acc": d_ba,
        "ci95_bal_acc": [float(np.percentile(dba_r, 2.5)), float(np.percentile(dba_r, 97.5))],
        "boot_p_bal_acc": p_ba,
        "delta_f1": d_f1,
        "ci95_f1": [float(np.percentile(df1_r, 2.5)), float(np.percentile(df1_r, 97.5))],
        "boot_p_f1": p_f1,
        "mcnemar_a_only": a_only,
        "mcnemar_b_only": b_only,
        "mcnemar_p": mc_p,
    }

    if lot_ids is not None:
        # Vectorized 30-lot-clustered bootstrap (precompute per-lot confusion counts!)
        gc_lots = np.unique(lot_ids[y_true == 0])
        zgc_lots = np.unique(lot_ids[y_true == 1])
        all_lots = np.concatenate([gc_lots, zgc_lots])
        n_g, n_z = len(gc_lots), len(zgc_lots)

        def _lot_counts(pred_arr):
            L = len(all_lots)
            tp_l = np.zeros(L); tn_l = np.zeros(L); fp_l = np.zeros(L); fn_l = np.zeros(L)
            for li, lid in enumerate(all_lots):
                m = (lot_ids == lid)
                yt_m, yp_m = y_true[m], pred_arr[m]
                tp_l[li] = ((yt_m == 1) & (yp_m == 1)).sum()
                tn_l[li] = ((yt_m == 0) & (yp_m == 0)).sum()
                fp_l[li] = ((yt_m == 0) & (yp_m == 1)).sum()
                fn_l[li] = ((yt_m == 1) & (yp_m == 0)).sum()
            return tp_l, tn_l, fp_l, fn_l

        tpa, tna, fpa, fna = _lot_counts(pred_a)
        tpb, tnb, fpb, fnb = _lot_counts(pred_b)
        g_idx = rng.integers(0, n_g, size=(B, n_g))
        z_idx = rng.integers(n_g, n_g + n_z, size=(B, n_z))
        draw = np.concatenate([g_idx, z_idx], axis=1)

        def _metrics_from_draw(tp_l, tn_l, fp_l, fn_l):
            tp = tp_l[draw].sum(axis=1); tn = tn_l[draw].sum(axis=1)
            fp = fp_l[draw].sum(axis=1); fn = fn_l[draw].sum(axis=1)
            ba = 0.5 * (tp / np.maximum(tp + fn, 1.0) + tn / np.maximum(tn + fp, 1.0))
            f1 = 0.5 * ((2.0 * tp) / np.maximum(2.0 * tp + fp + fn, 1.0) + (2.0 * tn) / np.maximum(2.0 * tn + fn + fp, 1.0))
            return ba, f1

        ba_ca, f1_ca = _metrics_from_draw(tpa, tna, fpa, fna)
        ba_cb, f1_cb = _metrics_from_draw(tpb, tnb, fpb, fnb)
        dba_c = ba_ca - ba_cb
        df1_c = f1_ca - f1_cb
        res["lot_ci95_bal_acc"] = [float(np.percentile(dba_c, 2.5)), float(np.percentile(dba_c, 97.5))]
        res["lot_boot_p_bal_acc"] = max(min(float(2.0 * min((dba_c <= 0).mean(), (dba_c >= 0).mean())), 1.0), 2.0 / (len(dba_c) + 1))
        res["lot_ci95_f1"] = [float(np.percentile(df1_c, 2.5)), float(np.percentile(df1_c, 97.5))]
        res["lot_boot_p_f1"] = max(min(float(2.0 * min((df1_c <= 0).mean(), (df1_c >= 0).mean())), 1.0), 2.0 / (len(df1_c) + 1))

    return res


def assign_commercial_lots(A_adp, y, folders, is_dup):
    A_rel = A_adp[:, 2:] / (A_adp[:, 2:].sum(axis=1, keepdims=True) + 1e-12)
    lot_ids = np.array([""] * len(y), dtype=object)

    for cls, prefix, ref_folder in [(0, "GC", "GC(2022.4.12)"), (1, "ZGC", "ZGC(2022.4.12)")]:
        m_ref = (folders == ref_folder) & is_dup
        ref_idx = np.where(m_ref)[0]
        R = A_rel[ref_idx]
        Rz = (R - R.mean(axis=0)) / (R.std(axis=0) + 1e-12)
        for k, gi in enumerate(ref_idx):
            lot_ids[gi] = f"{prefix}_{k+1:02d}"

        for fn in np.unique(folders[y == cls]):
            f_idx = np.where((folders == fn) & (~m_ref) & (y == cls))[0]
            if len(f_idx) == 0:
                continue
            O = A_rel[f_idx]
            if len(f_idx) >= 5:
                Oz = (O - O.mean(axis=0)) / (O.std(axis=0) + 1e-12)
            else:
                Oz = (O - R.mean(axis=0)) / (R.std(axis=0) + 1e-12)
            S = (Oz @ Rz.T) / (np.linalg.norm(Oz, axis=1, keepdims=True) * np.linalg.norm(Rz, axis=1, keepdims=True).T + 1e-12)
            if len(f_idx) <= len(ref_idx):
                ri, ci = linear_sum_assignment(-S)
                for r_i, c_i in zip(ri, ci):
                    lot_ids[f_idx[r_i]] = f"{prefix}_{c_i+1:02d}"
            else:
                for r_i in range(len(f_idx)):
                    lot_ids[f_idx[r_i]] = f"{prefix}_{int(np.argmax(S[r_i]))+1:02d}"
    return lot_ids


def eval_adaptive_lr_from_tables(Atr_adp, y_tr, Ate_adp, exclude_early=False, normalized=False):
    results = {}
    p_cols = list(range(2, Atr_adp.shape[1])) if exclude_early else list(range(0, Atr_adp.shape[1]))
    if (not exclude_early) and (not normalized):
        p02_tr = np.log10(Atr_adp[:, 1] + 1e-6)
        p02_te = np.log10(Ate_adp[:, 1] + 1e-6)
        pr = _1d_probs(p02_tr, y_tr, p02_te)
        results["Adaptive Single-Peak P02"] = (pr[None, :], (pr >= 0.5).astype(int), pr)

        rat_tr = np.log10((Atr_adp[:, 1] + 1e-6) / (Atr_adp[:, 22] + 1e-6))
        rat_te = np.log10((Ate_adp[:, 1] + 1e-6) / (Ate_adp[:, 22] + 1e-6))
        pr = _1d_probs(rat_tr, y_tr, rat_te)
        results["Adaptive Peak-Ratio P02/P23"] = (pr[None, :], (pr >= 0.5).astype(int), pr)

    Atr_p = Atr_adp[:, p_cols].copy()
    Ate_p = Ate_adp[:, p_cols].copy()
    if normalized:
        Atr_p = Atr_p / (Atr_p.sum(axis=1, keepdims=True) + 1e-9)
        Ate_p = Ate_p / (Ate_p.sum(axis=1, keepdims=True) + 1e-9)
    Ftr = np.log1p(1000.0 * Atr_p) if not normalized else np.log1p(100.0 * Atr_p)
    Fte = np.log1p(1000.0 * Ate_p) if not normalized else np.log1p(100.0 * Ate_p)
    sc = StandardScaler().fit(Ftr)
    lr = LogisticRegression(C=1.0, max_iter=1000).fit(sc.transform(Ftr), y_tr)
    pr_lr = lr.predict_proba(sc.transform(Fte))[:, 1]
    lr_name = ("Adaptive 22-Peak LR" if exclude_early else "Adaptive 24-Peak LR") + (" (Norm)" if normalized else "")
    results[lr_name] = (pr_lr[None, :], (pr_lr >= 0.5).astype(int), pr_lr)
    return results


def fit_eval_kw_suite(Xtr_kw, y_tr, Xte_kw, y_te, t_c, sel_waves, normalized=False, run_cnns=False, seeds=SEEDS):
    """Low-RAM (<20 MB) suite matching v5 per-seed mixup parity bit-for-bit."""
    results = {}
    Xtr_bal, Xte_bal, ch_sc = balance_channels(Xtr_kw, Xte_kw)
    if normalized:
        Xtr_bal = normalize_3d_per_sample(Xtr_bal)
        Xte_bal = normalize_3d_per_sample(Xte_bal)

    if run_cnns and normalized:
        B_bins = 256
        tr_b = Xtr_bal[:, : (Xtr_bal.shape[1] // B_bins) * B_bins, :].reshape(len(Xtr_bal), B_bins, -1, 5).mean(axis=2).reshape(len(Xtr_bal), -1)
        te_b = Xte_bal[:, : (Xte_bal.shape[1] // B_bins) * B_bins, :].reshape(len(Xte_bal), B_bins, -1, 5).mean(axis=2).reshape(len(Xte_bal), -1)
        sc_p = StandardScaler().fit(tr_b)
        pls = PLSRegression(n_components=min(6, len(Xtr_bal) - 2)).fit(sc_p.transform(tr_b), y_tr.astype(float))
        pr_pls = np.clip(pls.predict(sc_p.transform(te_b)).ravel(), 0.0, 1.0)
        results["PLS-DA (5-Wave, Norm)"] = (pr_pls[None, :], (pr_pls >= 0.5).astype(int), pr_pls)

        Xtr_al, Xte_al = align_chromatograms_xcorr(Xtr_bal, Xte_bal)
        xt_te_1d = torch.tensor(np.transpose(Xte_al[:, ::8, :], (0, 2, 1)), dtype=torch.float32)
        p_seeds_1d = []
        for s in seeds:
            mdl_1d, _ = fit_torch_baseline("1dcnn", Xtr_al, y_tr, seed=s, n_classes=2, epochs=55, augment=True)
            mdl_1d.eval()
            with torch.no_grad():
                pr_s = torch.softmax(mdl_1d(xt_te_1d), dim=-1)[:, 1].cpu().numpy()
            p_seeds_1d.append(pr_s)
            del mdl_1d
        ps1 = np.vstack(p_seeds_1d)
        results["1D-CNN (RT-Aligned, Norm)"] = (ps1, (ps1.mean(0) >= 0.5).astype(int), ps1.mean(0))
        gc.collect()

    ones_sc = np.ones(len(sel_waves), dtype=np.float32)
    if normalized:
        te_graphs_full = [build_sc_peakchain_graph(Xte_bal[i], t_c, sel_waves, float(y_te[i]), f"te_{i}", ones_sc) for i in range(len(Xte_bal))]
    else:
        te_graphs_full = [build_sc_peakchain_graph(Xte_kw[i], t_c, sel_waves, float(y_te[i]), f"te_{i}", ch_sc) for i in range(len(Xte_kw))]
    te_graphs_t01 = filter_graph_edges(te_graphs_full, keep_types=(0, 1))

    target_pc = max(36, int(np.sum(y_tr == 0)) + 12)
    suf = " (Norm)" if normalized else ""
    archs = ["NodeOnly_50k", "NodeEdge_50k", "LocalGNN_T01_50k", "FullGNN_50k"]
    p_accum = {a: [] for a in archs}
    for s in seeds:
        if normalized:
            Xtr_aug, ytr_aug = in_fold_train_mixup_only(Xtr_bal, y_tr, target_per_class=target_pc, seed=s)
            trg_full = [build_sc_peakchain_graph(Xtr_aug[i], t_c, sel_waves, float(ytr_aug[i]), f"tr_{i}", ones_sc) for i in range(len(Xtr_aug))]
        else:
            Xtr_aug, ytr_aug = in_fold_train_mixup_only(Xtr_kw, y_tr, target_per_class=target_pc, seed=s)
            trg_full = [build_sc_peakchain_graph(Xtr_aug[i], t_c, sel_waves, float(ytr_aug[i]), f"tr_{i}", ch_sc) for i in range(len(Xtr_aug))]
        trg_t01 = filter_graph_edges(trg_full, keep_types=(0, 1))
        for arch in archs:
            trg = trg_t01 if arch == "LocalGNN_T01_50k" else trg_full
            teg = te_graphs_t01 if arch == "LocalGNN_T01_50k" else te_graphs_full
            mdl = fit_graph_model(trg, arch, seed=s, epochs=60)
            p_accum[arch].append(predict_graph_probs(mdl, teg))
            del mdl
        del trg_full, trg_t01
    for arch in archs:
        ps = np.vstack(p_accum[arch])
        results[f"{arch}{suf}"] = (ps, (ps.mean(0) >= 0.5).astype(int), ps.mean(0))
    del te_graphs_full, te_graphs_t01
    gc.collect()
    return results


def summarize_subsets(y_te, folders_te, probs_seeds):
    _, pred_ens, p_ens = eval_metrics(y_te, probs_seeds)
    subsets = {
        "All_124": np.ones(len(y_te), dtype=bool),
        "Win30": np.isin(folders_te, ["GC(2022.1.9)", "ZGC(2022.1.14)"]),
        "Conc18": np.isin(folders_te, ["ZGC(2022.3.23)", "ZGC(2022.3.30)"]),
        "Apr16_15": folders_te == "ZGZ(2022.04.16)",
        "Sum30": np.isin(folders_te, ["GC(2022.6.21)", "ZGC(2022.6.21)"]),
    }
    sub_out = {}
    for sname, sm in subsets.items():
        if sm.sum() == 0:
            continue
        mt, _, _ = eval_metrics(y_te[sm], probs_seeds[:, sm])
        sub_out[sname] = mt
    per_folder = {}
    for fn in sorted(np.unique(folders_te)):
        fm = folders_te == fn
        per_folder[fn] = {
            "n": int(fm.sum()),
            "correct": int((pred_ens[fm] == y_te[fm]).sum()),
            "recall": float(accuracy_score(y_te[fm], pred_ens[fm])),
        }
    return sub_out, per_folder, pred_ens, p_ens


def main():
    torch.set_num_threads(1)
    t0 = time.time()
    print("=" * 80, flush=True)
    print("STEP 9 (v6): ADAPTIVE BASELINES, NORMALIZATION, 8-STD TRACKING & LOT-CLUSTERED STATS", flush=True)
    print("=" * 80, flush=True)

    # Load longitudinal cache and immediately free unused copies
    npz = np.load(CACHE_DIR / "licorice_longitudinal_6month_asls.npz", allow_pickle=True)
    X_raw_all = npz["X_proc"]
    y_all = npz["y"]
    folders_all = npz["folders"]
    is_dup_all = npz["is_dup_train"]
    t_ax = npz["time_axis"]
    w_ax = npz["wave_axis"]
    npz.close()
    del npz

    peaks_df = pd.read_csv(RESULTS_DIR / "peaks_uv_characterization_licorice.csv").rename(columns={"Quant_Wave_nm": "Lambda_nm"})
    p23_r = peaks_df[peaks_df["Peak_ID"] == "P23"].iloc[0]
    w23_i = int(np.argmin(np.abs(w_ax - float(p23_r["Lambda_nm"]))))
    t23_m = (t_ax >= float(p23_r["RT_min"]) - 0.5) & (t_ax <= float(p23_r["RT_min"]) + 0.5)
    clean_m = (X_raw_all.max(axis=(1, 2)) >= 0.10) & (X_raw_all[:, t23_m, w23_i].max(axis=1) >= 0.10)

    X_c = X_raw_all[clean_m].copy()
    y_c = y_all[clean_m].copy()
    f_c = folders_all[clean_m].copy()
    dup_c = is_dup_all[clean_m].copy()
    del X_raw_all
    gc.collect()

    # Load exact canonical 30-sample training cache for bit-for-bit parity with v5 Tables 2-6
    tr_npz = np.load(CACHE_DIR / "licorice_real_30_asls.npz", allow_pickle=True)
    X_tr_orig = tr_npz["X_proc"].copy()
    y_tr_orig = tr_npz["y"].copy()
    tr_npz.close()
    del tr_npz
    gc.collect()

    tr_idx = np.where(dup_c)[0]
    ext_idx = np.where(~dup_c)[0]
    y_ext = y_c[ext_idx]
    f_ext = f_c[ext_idx]
    print(f"Clean cohort: n={len(X_c)} (Train={len(tr_idx)}, External={len(ext_idx)})", flush=True)

    # =========================================================================
    # PART 1: ALL 8 MSI-L1 STANDARDS (+ P01, P02) TRACKING & PRE-COMPUTED TABLES
    # =========================================================================
    print("\n--- PART 1: ALL 8 MSI-L1 STANDARDS + P01/P02 TRACKING & MULTI-PEAK CONC RATIO ---", flush=True)
    ref_uv_orig = fit_landmark_references(X_tr_orig, y_tr_orig, peaks_df, t_ax)
    A_fix_all, A_adp_full_all, H_adp_all, RT_adp_all, FWHM_adp_all = extract_landmark_adaptive_table(
        X_c, peaks_df, ref_uv_orig, t_ax, w_ax, include_early_landmark=True
    )
    _, A_adp_e5_all, _, _, _ = extract_landmark_adaptive_table(
        X_c, peaks_df, ref_uv_orig, t_ax, w_ax, include_early_landmark=False
    )
    # Also extract adaptive tables on canonical X_tr_orig for exact training parity
    _, A_adp_full_tr_orig, _, _, _ = extract_landmark_adaptive_table(
        X_tr_orig, peaks_df, ref_uv_orig, t_ax, w_ax, include_early_landmark=True
    )
    _, A_adp_e5_tr_orig, _, _, _ = extract_landmark_adaptive_table(
        X_tr_orig, peaks_df, ref_uv_orig, t_ax, w_ax, include_early_landmark=False
    )

    lot_ids_all = assign_commercial_lots(A_adp_full_all, y_c, f_c, dup_c)
    lot_ids_ext = lot_ids_all[ext_idx]

    epochs_def = [
        ("Winter", "GC(2022.1.9)", "ZGC(2022.1.14)"),
        ("Spring", "GC(2022.4.12)", "ZGC(2022.4.12)"),
        ("Summer", "GC(2022.6.21)", "ZGC(2022.6.21)"),
    ]
    mz_spr = (f_c == "ZGC(2022.4.12)") & dup_c
    mz_323 = f_c == "ZGC(2022.3.23)"
    mz_330 = f_c == "ZGC(2022.3.30)"

    std_tracking = []
    c323_8, c330_8 = [], []
    for p_i, (_, r) in enumerate(peaks_df.iterrows()):
        pid = r["Peak_ID"]
        if pid not in STD_META:
            continue
        cname, ccls = STD_META[pid]
        rt0, lam0 = float(r["RT_min"]), float(r["Lambda_nm"])
        row_d = {
            "Peak_ID": pid, "Compound": cname, "Class": ccls,
            "RT_ref_min": rt0, "Lambda_nm": lam0,
            "FWHM_spr_min": round(float(FWHM_adp_all[(f_c == "GC(2022.4.12)") if pid not in ("P01", "P02") else mz_spr, p_i].mean()), 4),
        }
        for ename, gcf, zgcf in epochs_def:
            mg = f_c == gcf
            mz = (f_c == zgcf) & (dup_c if zgcf == "ZGC(2022.4.12)" else True)
            drt_g = float(RT_adp_all[mg, p_i].mean() - rt0)
            drt_z = float(RT_adp_all[mz, p_i].mean() - rt0)
            fc_fix = float(A_fix_all[mz, p_i].mean() / (A_fix_all[mg, p_i].mean() + 1e-12))
            fc_adp = float(A_adp_full_all[mz, p_i].mean() / (A_adp_full_all[mg, p_i].mean() + 1e-12))
            fc_h = float(H_adp_all[mz, p_i].mean() / (H_adp_all[mg, p_i].mean() + 1e-12))
            fw_g = float(FWHM_adp_all[mg, p_i].mean())
            margin_gc = 0.12 - (abs(drt_g) + 0.5 * fw_g)
            row_d[f"{ename}_dRT_GC"] = round(drt_g, 4)
            row_d[f"{ename}_dRT_ZGC"] = round(drt_z, 4)
            row_d[f"{ename}_diff_s"] = round((drt_g - drt_z) * 60.0, 2)
            row_d[f"{ename}_FC_fixed"] = round(fc_fix, 2)
            row_d[f"{ename}_FC_adap"] = round(fc_adp, 2)
            row_d[f"{ename}_FC_height"] = round(fc_h, 2)
            row_d[f"{ename}_fixed_tail_margin_GC"] = round(margin_gc, 4)
        c323 = float(A_adp_full_all[mz_323, p_i].mean() / (A_adp_full_all[mz_spr, p_i].mean() + 1e-12))
        c330 = float(A_adp_full_all[mz_330, p_i].mean() / (A_adp_full_all[mz_spr, p_i].mean() + 1e-12))
        row_d["ConcRatio_323"] = round(c323, 2)
        row_d["ConcRatio_330"] = round(c330, 2)
        if pid not in ("P01", "P02"):
            c323_8.append(c323); c330_8.append(c330)
        std_tracking.append(row_d)
        print(f"  {pid} {cname:24s} | Win adp={row_d['Winter_FC_adap']:.2f} (fix={row_d['Winter_FC_fixed']:6.2f}) | "
              f"Spr adp={row_d['Spring_FC_adap']:.2f} | Sum fix={row_d['Summer_FC_fixed']:.2f} adp={row_d['Summer_FC_adap']:.2f} "
              f"h={row_d['Summer_FC_height']:.2f} diff={row_d['Summer_diff_s']:+.2f}s | Conc={c323:.2f}/{c330:.2f}x", flush=True)

    r22_323 = A_adp_full_all[mz_323, 2:].mean(axis=0) / (A_adp_full_all[mz_spr, 2:].mean(axis=0) + 1e-12)
    r22_330 = A_adp_full_all[mz_330, 2:].mean(axis=0) / (A_adp_full_all[mz_spr, 2:].mean(axis=0) + 1e-12)
    tot_3d = X_c.sum(axis=(1, 2))
    conc_summary = {
        "8_MSI_L1_323_median": round(float(np.median(c323_8)), 2),
        "8_MSI_L1_323_iqr": [round(float(np.percentile(c323_8, 25)), 2), round(float(np.percentile(c323_8, 75)), 2)],
        "8_MSI_L1_330_median": round(float(np.median(c330_8)), 2),
        "8_MSI_L1_330_iqr": [round(float(np.percentile(c330_8, 25)), 2), round(float(np.percentile(c330_8, 75)), 2)],
        "22_endog_323_median": round(float(np.median(r22_323)), 2),
        "22_endog_323_iqr": [round(float(np.percentile(r22_323, 25)), 2), round(float(np.percentile(r22_323, 75)), 2)],
        "22_endog_330_median": round(float(np.median(r22_330)), 2),
        "22_endog_330_iqr": [round(float(np.percentile(r22_330, 25)), 2), round(float(np.percentile(r22_330, 75)), 2)],
        "total_3d_abs_323": round(float(tot_3d[mz_323].mean() / tot_3d[mz_spr].mean()), 2),
        "total_3d_abs_330": round(float(tot_3d[mz_330].mean() / tot_3d[mz_spr].mean()), 2),
    }
    pd.DataFrame(std_tracking).to_csv(RESULTS_DIR / "longitudinal_8standards_3epoch_audit.csv", index=False)

    # Pre-select ALL CD-KWS wavelengths needed across Part 2, Part 3, and Part 4, THEN free the 400 MB 309-ch tensor!
    tm_e5 = t_ax >= 2.00
    t_e5 = t_ax[tm_e5]

    kw_full_orig, _, _ = select_chromophore_diverse_wavelengths(X_tr_orig, y_tr_orig, w_ax, top_k=5, min_wave_gap=15.0)
    kw_full_orig = np.sort(kw_full_orig)
    kw_e5_orig, _, _ = select_chromophore_diverse_wavelengths(X_tr_orig[:, tm_e5, :], y_tr_orig, w_ax, top_k=5, min_wave_gap=15.0)
    kw_e5_orig = np.sort(kw_e5_orig)

    # Pre-slice lightweight 5-wave arrays for Part 2
    Xtr_orig_kw_full = X_tr_orig[:, :, kw_full_orig].copy()
    Xext_kw_full = X_c[ext_idx][:, :, kw_full_orig].copy()
    Xtr_orig_kw_e5 = X_tr_orig[:, tm_e5, :][:, :, kw_e5_orig].copy()
    Xext_kw_e5 = X_c[ext_idx][:, tm_e5, :][:, :, kw_e5_orig].copy()

    # Pre-select CD-KWS & slice lightweight 5-wave arrays for Part 3 (9 transfers)
    ep_masks = {
        "E1_Win": np.isin(f_c, ["GC(2022.1.9)", "ZGC(2022.1.14)"]),
        "E2_Spr": ((f_c == "GC(2022.4.12)") | ((f_c == "ZGC(2022.4.12)") & dup_c)),
        "E3_Sum": np.isin(f_c, ["GC(2022.6.21)", "ZGC(2022.6.21)"]),
    }
    transfers = [
        ("E1->E2", ["E1_Win"], "E2_Spr"),
        ("E1->E3", ["E1_Win"], "E3_Sum"),
        ("E2->E1", ["E2_Spr"], "E1_Win"),
        ("E2->E3", ["E2_Spr"], "E3_Sum"),
        ("E3->E1", ["E3_Sum"], "E1_Win"),
        ("E3->E2", ["E3_Sum"], "E2_Spr"),
        ("LOEO:E2+E3->E1", ["E2_Spr", "E3_Sum"], "E1_Win"),
        ("LOEO:E1+E3->E2", ["E1_Win", "E3_Sum"], "E2_Spr"),
        ("LOEO:E1+E2->E3", ["E1_Win", "E2_Spr"], "E3_Sum"),
    ]
    tr_slices_p3 = {}
    for tname, tr_eps, te_ep in transfers:
        m_tr = np.zeros(len(y_c), dtype=bool)
        for e in tr_eps:
            m_tr |= ep_masks[e]
        m_te = ep_masks[te_ep]
        # Ref UV & adaptive tables fitted strictly on training epoch(s)!
        ref_uv_t = fit_landmark_references(X_c[m_tr], y_c[m_tr], peaks_df, t_ax)
        _, Atr_f, _, _, _ = extract_landmark_adaptive_table(X_c[m_tr], peaks_df, ref_uv_t, t_ax, w_ax, True)
        _, Ate_f, _, _, _ = extract_landmark_adaptive_table(X_c[m_te], peaks_df, ref_uv_t, t_ax, w_ax, True)
        _, Atr_e, _, _, _ = extract_landmark_adaptive_table(X_c[m_tr], peaks_df, ref_uv_t, t_ax, w_ax, False)
        _, Ate_e, _, _, _ = extract_landmark_adaptive_table(X_c[m_te], peaks_df, ref_uv_t, t_ax, w_ax, False)
        kf, _, _ = select_chromophore_diverse_wavelengths(X_c[m_tr], y_c[m_tr], w_ax, top_k=5, min_wave_gap=15.0)
        kf = np.sort(kf)
        ke, _, _ = select_chromophore_diverse_wavelengths(X_c[m_tr][:, tm_e5, :], y_c[m_tr], w_ax, top_k=5, min_wave_gap=15.0)
        ke = np.sort(ke)
        tr_slices_p3[tname] = {
            "y_tr": y_c[m_tr].copy(), "y_te": y_c[m_te].copy(),
            "Atr_f": Atr_f, "Ate_f": Ate_f, "Atr_e": Atr_e, "Ate_e": Ate_e,
            "wf": w_ax[kf].copy(), "we": w_ax[ke].copy(),
            "Xtr_f": X_c[m_tr][:, :, kf].copy(), "Xte_f": X_c[m_te][:, :, kf].copy(),
            "Xtr_e": X_c[m_tr][:, tm_e5, :][:, :, ke].copy(), "Xte_e": X_c[m_te][:, tm_e5, :][:, :, ke].copy(),
        }

    # Pre-slice lightweight 5-wave arrays for Part 4 (5-fold Lot-Disjoint Cross-Date!)
    tr_lots = lot_ids_all[tr_idx]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    ld_slices = []
    for fold_i, (tr_f, val_f) in enumerate(skf.split(X_c[tr_idx], y_c[tr_idx])):
        tr_gi = tr_idx[tr_f]
        unseen_lots = set(tr_lots[val_f])
        te_gi = np.array([gi for gi in ext_idx if lot_ids_all[gi] in unseen_lots], dtype=int)
        kf, _, _ = select_chromophore_diverse_wavelengths(X_c[tr_gi], y_c[tr_gi], w_ax, top_k=5, min_wave_gap=15.0)
        kf = np.sort(kf)
        ke, _, _ = select_chromophore_diverse_wavelengths(X_c[tr_gi][:, tm_e5, :], y_c[tr_gi], w_ax, top_k=5, min_wave_gap=15.0)
        ke = np.sort(ke)
        ld_slices.append({
            "fold": fold_i, "y_tr": y_c[tr_gi].copy(), "y_te": y_c[te_gi].copy(), "f_te": f_c[te_gi].copy(),
            "Atr_f": A_adp_full_all[tr_gi].copy(), "Ate_f": A_adp_full_all[te_gi].copy(),
            "Atr_e": A_adp_e5_all[tr_gi].copy(), "Ate_e": A_adp_e5_all[te_gi].copy(),
            "wf": w_ax[kf].copy(), "we": w_ax[ke].copy(),
            "Xtr_f": X_c[tr_gi][:, :, kf].copy(), "Xte_f": X_c[te_gi][:, :, kf].copy(),
            "Xtr_e": X_c[tr_gi][:, tm_e5, :][:, :, ke].copy(), "Xte_e": X_c[te_gi][:, tm_e5, :][:, :, ke].copy(),
        })

    # FREE ALL HUGE 309-CHANNEL ARRAYS BEFORE ANY PYTORCH TRAINING!
    del X_c, X_tr_orig
    gc.collect()
    print("  Freed 309-channel tensors cleanly; peak RAM minimized before PyTorch loops.", flush=True)

    # =========================================================================
    # PART 2: ZERO-SHOT n=124 BENCHMARK (UNNORMALIZED + NORMALIZED + ADAPTIVE LR)
    # =========================================================================
    print("\n--- PART 2A: FULL RT WINDOW (1.15-18.50 min) ON n=124 REAL RUNS ---", flush=True)
    full_all = {}
    full_all.update(eval_adaptive_lr_from_tables(A_adp_full_tr_orig, y_tr_orig, A_adp_full_all[ext_idx], exclude_early=False, normalized=False))
    full_all.update(eval_adaptive_lr_from_tables(A_adp_full_tr_orig, y_tr_orig, A_adp_full_all[ext_idx], exclude_early=False, normalized=True))
    full_all.update(fit_eval_kw_suite(Xtr_orig_kw_full, y_tr_orig, Xext_kw_full, y_ext, t_ax, w_ax[kw_full_orig], normalized=False, run_cnns=False))
    full_all.update(fit_eval_kw_suite(Xtr_orig_kw_full, y_tr_orig, Xext_kw_full, y_ext, t_ax, w_ax[kw_full_orig], normalized=True, run_cnns=True))

    full_summary, full_per_folder, full_preds = {}, {}, {}
    for mname, (ps, _, _) in full_all.items():
        sub_out, pf_out, prd2, _ = summarize_subsets(y_ext, f_ext, ps)
        full_summary[mname] = sub_out
        full_per_folder[mname] = pf_out
        full_preds[mname] = prd2
        a = sub_out["All_124"]
        print(f"  {mname:30s} | BalAcc={a['ens_bal_acc']:.3f} F1={a['ens_f1']:.3f} AUC={a['ens_auc']:.3f} "
              f"GC={a['ens_spec_gc']:.2f} ZGC={a['ens_sens_zgc']:.2f} | Win={sub_out['Win30']['ens_f1']:.3f} "
              f"Conc18={sub_out['Conc18']['ens_acc']:.3f} Apr16={sub_out['Apr16_15']['ens_acc']:.3f} Sum={sub_out['Sum30']['ens_f1']:.3f}", flush=True)

    print("\n--- PART 2B: EARLY-MARKER-EXCLUDED (RT >= 2.00 min) ON n=124 REAL RUNS ---", flush=True)
    e5_all = {}
    e5_all.update(eval_adaptive_lr_from_tables(A_adp_e5_tr_orig, y_tr_orig, A_adp_e5_all[ext_idx], exclude_early=True, normalized=False))
    e5_all.update(eval_adaptive_lr_from_tables(A_adp_e5_tr_orig, y_tr_orig, A_adp_e5_all[ext_idx], exclude_early=True, normalized=True))
    e5_all.update(fit_eval_kw_suite(Xtr_orig_kw_e5, y_tr_orig, Xext_kw_e5, y_ext, t_e5, w_ax[kw_e5_orig], normalized=False, run_cnns=False))
    e5_all.update(fit_eval_kw_suite(Xtr_orig_kw_e5, y_tr_orig, Xext_kw_e5, y_ext, t_e5, w_ax[kw_e5_orig], normalized=True, run_cnns=True))

    e5_summary, e5_per_folder, e5_preds = {}, {}, {}
    for mname, (ps, _, _) in e5_all.items():
        sub_out, pf_out, prd2, _ = summarize_subsets(y_ext, f_ext, ps)
        e5_summary[mname] = sub_out
        e5_per_folder[mname] = pf_out
        e5_preds[mname] = prd2
        a = sub_out["All_124"]
        print(f"  {mname:30s} | BalAcc={a['ens_bal_acc']:.3f} F1={a['ens_f1']:.3f} AUC={a['ens_auc']:.3f} "
              f"GC={a['ens_spec_gc']:.2f} ZGC={a['ens_sens_zgc']:.2f} | Win={sub_out['Win30']['ens_f1']:.3f} "
              f"Conc18={sub_out['Conc18']['ens_acc']:.3f} Apr16={sub_out['Apr16_15']['ens_acc']:.3f} Sum={sub_out['Sum30']['ens_f1']:.3f}", flush=True)

    # Unified paired statistics (run-level bootstrap + exact McNemar + 30-lot-clustered bootstrap)
    print("\n--- PART 2C: UNIFIED PAIRED STATISTICS (RUN-LEVEL + EXACT McNEMAR + 30-LOT CLUSTERED) ---", flush=True)
    stats_v6 = {
        "full_raw_vs_NodeOnly50k": {},
        "full_norm_vs_LocalGNN_Norm": {},
        "full_norm_vs_NodeOnly_Norm": {},
        "e5_raw_vs_LocalGNN50k": {},
        "e5_norm_vs_LocalGNN_Norm": {},
        "e5_norm_vs_NodeOnly_Norm": {},
        "e5_norm_vs_raw_same_arch": {},
    }
    for mname in full_preds:
        if mname != "NodeOnly_50k":
            stats_v6["full_raw_vs_NodeOnly50k"][mname] = paired_unified_stats(y_ext, full_preds["NodeOnly_50k"], full_preds[mname], lot_ids=lot_ids_ext)
        if mname != "LocalGNN_T01_50k (Norm)":
            stats_v6["full_norm_vs_LocalGNN_Norm"][mname] = paired_unified_stats(y_ext, full_preds["LocalGNN_T01_50k (Norm)"], full_preds[mname], lot_ids=lot_ids_ext)
        if mname != "NodeOnly_50k (Norm)":
            stats_v6["full_norm_vs_NodeOnly_Norm"][mname] = paired_unified_stats(y_ext, full_preds["NodeOnly_50k (Norm)"], full_preds[mname], lot_ids=lot_ids_ext)

    for mname in e5_preds:
        if mname != "LocalGNN_T01_50k":
            st = paired_unified_stats(y_ext, e5_preds["LocalGNN_T01_50k"], e5_preds[mname], lot_ids=lot_ids_ext)
            stats_v6["e5_raw_vs_LocalGNN50k"][mname] = st
            print(f"  [E5 Raw] LocalGNN vs {mname:26s}: dBA={st['delta_bal_acc']:+.3f} CI[{st['ci95_bal_acc'][0]:+.3f},{st['ci95_bal_acc'][1]:+.3f}] "
                  f"p={st['boot_p_bal_acc']:.4f} lot_p={st['lot_boot_p_bal_acc']:.4f} | McN {st['mcnemar_a_only']}:{st['mcnemar_b_only']} (p={st['mcnemar_p']:.4f})", flush=True)
        if mname != "LocalGNN_T01_50k (Norm)":
            st = paired_unified_stats(y_ext, e5_preds["LocalGNN_T01_50k (Norm)"], e5_preds[mname], lot_ids=lot_ids_ext)
            stats_v6["e5_norm_vs_LocalGNN_Norm"][mname] = st
            print(f"  [E5 Nrm] LocalGNN(N) vs {mname:23s}: dBA={st['delta_bal_acc']:+.3f} CI[{st['ci95_bal_acc'][0]:+.3f},{st['ci95_bal_acc'][1]:+.3f}] "
                  f"p={st['boot_p_bal_acc']:.4f} lot_p={st['lot_boot_p_bal_acc']:.4f} | McN {st['mcnemar_a_only']}:{st['mcnemar_b_only']} (p={st['mcnemar_p']:.4f})", flush=True)
        if mname != "NodeOnly_50k (Norm)":
            stats_v6["e5_norm_vs_NodeOnly_Norm"][mname] = paired_unified_stats(y_ext, e5_preds["NodeOnly_50k (Norm)"], e5_preds[mname], lot_ids=lot_ids_ext)

    for arch in ["Adaptive 22-Peak LR", "NodeOnly_50k", "NodeEdge_50k", "LocalGNN_T01_50k", "FullGNN_50k"]:
        st = paired_unified_stats(y_ext, e5_preds[f"{arch} (Norm)"], e5_preds[arch], lot_ids=lot_ids_ext)
        stats_v6["e5_norm_vs_raw_same_arch"][arch] = st
        print(f"  [Norm vs Raw E5] {arch:22s}: dBA={st['delta_bal_acc']:+.3f} dF1={st['delta_f1']:+.3f} McN={st['mcnemar_a_only']}:{st['mcnemar_b_only']} (p={st['mcnemar_p']:.4f})", flush=True)

    # =========================================================================
    # PART 3: 3-EPOCH BIDIRECTIONAL (6-PAIR) & 3-LOEO TRANSFERS
    # =========================================================================
    print("\n--- PART 3: 3-EPOCH BIDIRECTIONAL (6-PAIR) & 3-LOEO TRANSFERS ---", flush=True)
    v5_data = json.loads((RESULTS_DIR / "longitudinal_154_real_results.json").read_text(encoding="utf-8"))
    transfer_v6 = {"full_raw": {}, "full_norm": {}, "e5_raw": {}, "e5_norm": {}}
    for tname, _, _ in transfers:
        sl = tr_slices_p3[tname]
        # Raw: copy verified 5-seed v5 graph results + add fresh adaptive LR & ratio baselines
        for reg_key, v5_key, excl, Atr, Ate in [
            ("full_raw", "full", False, sl["Atr_f"], sl["Ate_f"]),
            ("e5_raw", "e5_wo_p01p02", True, sl["Atr_e"], sl["Ate_e"]),
        ]:
            transfer_v6[reg_key][tname] = dict(v5_data["part4_3epoch_transfer_and_loeo"][v5_key][tname])
            r_adp = eval_adaptive_lr_from_tables(Atr, sl["y_tr"], Ate, exclude_early=excl, normalized=False)
            for mn, (ps, _, _) in r_adp.items():
                mt, _, _ = eval_metrics(sl["y_te"], ps)
                transfer_v6[reg_key][tname][mn] = mt

        # Normalized: full 5-seed suite + normalized adaptive LR
        for reg_key, excl, Atr, Ate, Xtr_k, Xte_k, t_use, w_use in [
            ("full_norm", False, sl["Atr_f"], sl["Ate_f"], sl["Xtr_f"], sl["Xte_f"], t_ax, sl["wf"]),
            ("e5_norm", True, sl["Atr_e"], sl["Ate_e"], sl["Xtr_e"], sl["Xte_e"], t_e5, sl["we"]),
        ]:
            res_t = {}
            res_t.update(eval_adaptive_lr_from_tables(Atr, sl["y_tr"], Ate, exclude_early=excl, normalized=True))
            res_t.update(fit_eval_kw_suite(Xtr_k, sl["y_tr"], Xte_k, sl["y_te"], t_use, w_use, normalized=True, run_cnns=False))
            transfer_v6[reg_key][tname] = {}
            for mn, (ps, _, _) in res_t.items():
                mt, _, _ = eval_metrics(sl["y_te"], ps)
                transfer_v6[reg_key][tname][mn] = mt
        print(f"  Completed transfer {tname}", flush=True)

    pairs6 = [t[0] for t in transfers[:6]]
    loeo3 = [t[0] for t in transfers[6:]]
    print("\n=== 3-EPOCH TRANSFER SUMMARY (6-PAIR MEAN F1 / 3-LOEO MEAN F1) ===", flush=True)
    for reg_key in ["full_raw", "full_norm", "e5_raw", "e5_norm"]:
        print(f"  [{reg_key}]", flush=True)
        for mn in list(transfer_v6[reg_key][pairs6[0]].keys()):
            f6 = [transfer_v6[reg_key][k][mn]["ens_f1"] for k in pairs6]
            fl = [transfer_v6[reg_key][k][mn]["ens_f1"] for k in loeo3]
            print(f"    {mn:30s}: 6-Pair={np.mean(f6):.3f} ± {np.std(f6):.3f} | 3-LOEO={np.mean(fl):.3f} ± {np.std(fl):.3f}", flush=True)

    # =========================================================================
    # PART 4: STRICT 5-FOLD LOT-DISJOINT CROSS-DATE VALIDATION
    # =========================================================================
    print("\n--- PART 4: STRICT 5-FOLD LOT-DISJOINT CROSS-DATE VALIDATION ---", flush=True)
    ld_preds = {"full_raw": {}, "full_norm": {}, "e5_raw": {}, "e5_norm": {}}
    ld_y_all, ld_f_all = [], []
    for sl in ld_slices:
        ld_y_all.append(sl["y_te"])
        ld_f_all.append(sl["f_te"])
        for reg_key, excl, norm, Atr, Ate, Xtr_k, Xte_k, t_use, w_use in [
            ("full_raw", False, False, sl["Atr_f"], sl["Ate_f"], sl["Xtr_f"], sl["Xte_f"], t_ax, sl["wf"]),
            ("full_norm", False, True, sl["Atr_f"], sl["Ate_f"], sl["Xtr_f"], sl["Xte_f"], t_ax, sl["wf"]),
            ("e5_raw", True, False, sl["Atr_e"], sl["Ate_e"], sl["Xtr_e"], sl["Xte_e"], t_e5, sl["we"]),
            ("e5_norm", True, True, sl["Atr_e"], sl["Ate_e"], sl["Xtr_e"], sl["Xte_e"], t_e5, sl["we"]),
        ]:
            rf = {}
            rf.update(eval_adaptive_lr_from_tables(Atr, sl["y_tr"], Ate, exclude_early=excl, normalized=norm))
            rf.update(fit_eval_kw_suite(Xtr_k, sl["y_tr"], Xte_k, sl["y_te"], t_use, w_use, normalized=norm, run_cnns=False, seeds=[42, 43, 44]))
            for mn, (ps, _, _) in rf.items():
                ld_preds[reg_key].setdefault(mn, []).append(ps)
        print(f"  Lot-disjoint fold {sl['fold']+1}/5 done (unseen ext runs={len(sl['y_te'])})", flush=True)

    y_ld = np.concatenate(ld_y_all)
    f_ld = np.concatenate(ld_f_all)
    lot_disjoint_summary = {}
    for reg_key in ["full_raw", "full_norm", "e5_raw", "e5_norm"]:
        lot_disjoint_summary[reg_key] = {}
        print(f"  [Lot-Disjoint Cross-Date: {reg_key}, n={len(y_ld)}]", flush=True)
        for mn, ps_list in ld_preds[reg_key].items():
            ps_cat = np.concatenate(ps_list, axis=1)
            sub_out, _, _, _ = summarize_subsets(y_ld, f_ld, ps_cat)
            lot_disjoint_summary[reg_key][mn] = sub_out
            a = sub_out["All_124"]
            print(f"    {mn:30s}: BalAcc={a['ens_bal_acc']:.3f} F1={a['ens_f1']:.3f} AUC={a['ens_auc']:.3f} "
                  f"| Win={sub_out['Win30']['ens_f1']:.3f} Conc18={sub_out['Conc18']['ens_acc']:.3f} Sum={sub_out['Sum30']['ens_f1']:.3f}", flush=True)

    out_payload = {
        "cohort_provenance": {
            "total_raw_arw": 168,
            "excluded_aborted": 2,
            "excluded_solvent_blanks": 12,
            "clean_total": int(len(y_c)),
            "train_spring_2022_04_12": int(len(tr_idx)),
            "longitudinal_external_repreps": int(len(ext_idx)),
            "underlying_commercial_lots": 30,
            "gc_lots": 15,
            "zgc_lots": 15,
        },
        "part1_8standards_3epoch": std_tracking,
        "part1_multipeak_conc_summary": conc_summary,
        "part2_full_rt_window_n124": full_summary,
        "part2_full_rt_window_per_folder": full_per_folder,
        "part2_e5_wo_p01p02_n124": e5_summary,
        "part2_e5_wo_p01p02_per_folder": e5_per_folder,
        "part2_unified_stats": stats_v6,
        "part3_3epoch_transfers": transfer_v6,
        "part4_lot_disjoint_cross_date": lot_disjoint_summary,
    }
    out_path = RESULTS_DIR / "longitudinal_v6_adaptive_norm_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2)
    print(f"\nSaved complete v6 results to {out_path.name} in {(time.time()-t0)/60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
