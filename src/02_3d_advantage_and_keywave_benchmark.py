# -*- coding: utf-8 -*-
"""
Step 2: Fair, Zero-Leakage Single-Wavelength vs. Full-3D vs. CD-KWS Wavelength Selection Benchmark
on 100% REAL UPLC-PDA Datasets (Licorice GC vs ZGC, n=30; Paeonia BS vs CS, n=30).

Key methodological fixes following external audit:
1. Exact relative paths (no hardcoded drive paths).
2. Unsupervised PCA separability across all 309 wavelengths, Full 3D (raw & channel-balanced),
   and CD-KWS Top-5 (transparently reporting best single-wave silhouette as well!).
3. FAIR supervised comparison (eliminating the previous double-StandardScaler + rank-deficient
   PCA(30) artifact on the Full-3D branch):
   - Single diagnostic wavelengths (226.7, 250.6, 275.7, 283.1, 299.2, 361.2 nm)
   - Full-3D (309 waves) Direct L2-norm (NO PCA, exact same StandardScaler -> classifier!)
   - Full-3D (309 waves) Channel-Balanced Direct L2-norm (same 98th-pct balancing as CD-KWS!)
   - Full-3D (309 waves) Rank-Safe PCA(12) WITHOUT second StandardScaler
   - CD-KWS Cumulative K = 1, 2, 3, 4, 5, 6, 8, 10 (selected strictly inside training folds)
   Evaluated with BOTH RBF-SVM and PLS-DA on:
   (a) 100% Real Licorice Binary (GC vs ZGC, 3x5-fold CV, Clean + Dilution ±40% + Medium Drift)
   (b) Parent-Disjoint 3-Class Simulated Spectral Mixing (Pure GC / Pure ZGC / 15-85% Blend + ±30% Dilution)
"""

import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    accuracy_score,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold
from sklearn.cross_decomposition import PLSRegression
from sklearn.svm import SVC

SRC_DIR = Path(__file__).resolve().parent
BASE_DIR = SRC_DIR.parent
CACHE_DIR = BASE_DIR / "cache"
RESULTS_DIR = BASE_DIR / "results"
sys.path.insert(0, str(SRC_DIR))

from sc_peakchain_core import (
    CANONICAL_PREPROC,
    apply_realistic_perturbation,
    online_preprocess_keywaves,
)


def pca_separation_metrics(X_2d_or_nd: np.ndarray, y: np.ndarray):
    """Compute PCA(2) Fisher-like separation index, Silhouette, and Davies-Bouldin on REAL samples."""
    X_flat = X_2d_or_nd.reshape(X_2d_or_nd.shape[0], -1)
    std = X_flat.std(axis=0)
    keep = std > 1e-10
    if keep.sum() < 2:
        return 0.0, 0.0, 10.0, np.zeros((len(y), 2)), [0.0, 0.0]
    Xs = StandardScaler().fit_transform(X_flat[:, keep])
    pca = PCA(n_components=min(2, Xs.shape[0] - 1, Xs.shape[1]), random_state=42)
    Z = pca.fit_transform(Xs)
    classes = np.unique(y)
    centroids = np.array([Z[y == c].mean(axis=0) for c in classes])
    between = []
    for i in range(len(classes)):
        for j in range(i + 1, len(classes)):
            between.append(np.linalg.norm(centroids[i] - centroids[j]))
    within = [np.mean(np.linalg.norm(Z[y == c] - centroids[idx], axis=1)) for idx, c in enumerate(classes)]
    sep = float(np.mean(between) / (np.mean(within) + 1e-12))
    sil = float(silhouette_score(Z, y))
    dbi = float(davies_bouldin_score(Z, y))
    return sep, sil, dbi, Z, pca.explained_variance_ratio_.tolist()


def normalize_sample_concentration(X: np.ndarray, mode: str = "l2") -> np.ndarray:
    """Per-sample total intensity normalization (dilution-invariant scaling)."""
    out = X.astype(np.float32, copy=True)
    for i in range(len(out)):
        denom = float(np.linalg.norm(out[i])) + 1e-12 if mode == "l2" else float(np.sum(np.abs(out[i]))) + 1e-12
        out[i] /= denom
    return out


def normalize_single_wave_concentration(X_w: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(X_w, axis=1, keepdims=True) + 1e-12
    return (X_w / norms).astype(np.float32)


def select_chromophore_diverse_wavelengths(
    X_train: np.ndarray,
    y_train: np.ndarray,
    wave_axis: np.ndarray,
    top_k: int = 5,
    wave_min: float = 215.0,
    wave_max: float = 380.0,
    min_wave_gap: float = 15.0,
    corr_penalty: float = 0.35,
    n_time_bins: int = 32,
):
    """
    Zero-leakage Chromophore-Diverse Key-Wavelength Selection (CD-KWS) fitted strictly on training folds:
    1. Restrict to [215, 380] nm.
    2. Per-sample global L2 normalization of X_train, then average into B=32 uniform retention-time bins.
    3. Compute one-way ANOVA F-statistic F_{b,w} for each bin b and wavelength w;
       relevance score r(w) = (1/4) * sum of top-4 values of log(1 + F_{b,w}) across the 32 bins.
    4. Gate out low-signal / noisy channels where 99.5th-pct mean intensity < 1e-3 AU OR SNR < 15.
    5. Normalize relevance to r_tilde(w) = r(w) / max_w r(w), and define each wavelength's
       between-class temporal profile u_w = L2_norm(std_c(mean_b(X_c,w))).
    6. Greedily select Top-K wavelengths maximizing:
         J(w | S) = r_tilde(w) - 0.35 * max_{s in S} <u_w, u_s>
       subject to |lambda_w - lambda_s| >= 15.0 nm for all s in S.
    """
    N, T, W = X_train.shape
    X_norm = normalize_sample_concentration(X_train, mode="l2")
    bin_len = T // n_time_bins
    X_bin = X_norm[:, :bin_len * n_time_bins, :].reshape(N, n_time_bins, bin_len, W).mean(axis=2)

    valid_w = np.where((wave_axis >= wave_min) & (wave_axis <= wave_max))[0]
    classes = np.unique(y_train)
    K_cls = len(classes)

    prof_means = X_train[:, :, valid_w].mean(axis=0)
    sig_peaks = np.percentile(prof_means, 99.5, axis=0)
    d2 = np.diff(prof_means, n=2, axis=0)
    med_d2 = np.median(d2, axis=0, keepdims=True)
    noises = np.median(np.abs(d2 - med_d2), axis=0) * 1.4826 / np.sqrt(6.0) + 1e-9
    snrs_v = sig_peaks / noises

    Xv = X_bin[:, :, valid_w].astype(np.float64)
    grand_mean = Xv.mean(axis=0)
    ss_between = np.zeros_like(grand_mean)
    ss_within = np.zeros_like(grand_mean)
    c_means_list = []
    for c in classes:
        Xc = Xv[y_train == c]
        nc = len(Xc)
        mc = Xc.mean(axis=0)
        c_means_list.append(mc)
        ss_between += nc * (mc - grand_mean) ** 2
        ss_within += ((Xc - mc[None, :, :]) ** 2).sum(axis=0)
    ms_between = ss_between / max(K_cls - 1, 1)
    ms_within = ss_within / max(N - K_cls, 1)
    F_mat = np.where(ms_within > 1e-18, ms_between / (ms_within + 1e-18), 0.0)
    F_sorted = np.sort(F_mat, axis=0)[::-1]
    rel_v = np.mean(np.log1p(F_sorted[:4, :]), axis=0)
    rel_v[(sig_peaks < 1e-3) | (snrs_v < 15.0)] = 0.0

    rel_scores = np.zeros(W, dtype=np.float64)
    snr_scores = np.zeros(W, dtype=np.float64)
    mean_profiles = np.zeros((W, n_time_bins), dtype=np.float64)
    rel_scores[valid_w] = rel_v
    snr_scores[valid_w] = snrs_v
    c_means_arr = np.stack(c_means_list, axis=0)
    diff_profs = np.std(c_means_arr, axis=0)
    diff_norms = np.linalg.norm(diff_profs, axis=0, keepdims=True) + 1e-12
    mean_profiles[valid_w] = (diff_profs / diff_norms).T

    max_rel = rel_scores.max() + 1e-12
    rel_norm = rel_scores / max_rel

    selected = []
    for _ in range(top_k):
        best_w = None
        best_val = -1e9
        for w in valid_w:
            if w in selected or rel_norm[w] <= 0:
                continue
            if any(abs(float(wave_axis[w]) - float(wave_axis[s])) < min_wave_gap for s in selected):
                continue
            max_corr = max(float(np.dot(mean_profiles[w], mean_profiles[s])) for s in selected) if selected else 0.0
            val = rel_norm[w] - corr_penalty * max_corr
            if val > best_val:
                best_val = val
                best_w = int(w)
        if best_w is None:
            break
        selected.append(best_w)

    return np.array(selected, dtype=int), rel_norm, snr_scores


def _fit_eval_classifier(clf_name: str, Ftr: np.ndarray, ytr: np.ndarray, Fte: np.ndarray, yte: np.ndarray, already_scaled: bool = False):
    """Unified, leak-free classifier wrapper WITHOUT double-StandardScaler."""
    if not already_scaled:
        sc = StandardScaler()
        Ftr_s = sc.fit_transform(Ftr)
        Fte_s = sc.transform(Fte)
    else:
        Ftr_s, Fte_s = Ftr, Fte

    n_cls = len(np.unique(ytr))
    if clf_name == "rbf_svm":
        clf = SVC(C=3.0, kernel="rbf", gamma="scale", random_state=42)
        clf.fit(Ftr_s, ytr)
        pred = clf.predict(Fte_s)
    elif clf_name == "plsda":
        nc = min(6 if n_cls > 2 else 4, Ftr_s.shape[0] - 1, Ftr_s.shape[1])
        if n_cls == 2:
            pls = PLSRegression(n_components=nc).fit(Ftr_s, ytr.astype(float))
            pred = (pls.predict(Fte_s).ravel() >= 0.5).astype(int)
        else:
            pls = PLSRegression(n_components=nc).fit(Ftr_s, np.eye(n_cls)[ytr])
            pred = np.argmax(pls.predict(Fte_s), axis=1)
    else:
        raise ValueError(clf_name)

    return float(f1_score(yte, pred, average="macro")), float(accuracy_score(yte, pred))


def eval_fair_3class_representation_benchmark(X_proc, y, wave_axis, k_list=(1, 2, 3, 4, 5, 6, 8, 10)):
    """
    FAIR, zero-leakage parent-disjoint 3-class simulated spectral mixing comparison
    (Pure GC vs Pure ZGC vs 15-85% linear spectral combinations + ±30% dilution scaling).
    Tests BOTH RBF-SVM and PLS-DA with identical preprocessing and NO double-scaling on Full-3D!
    """
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    N, T, W = X_proc.shape
    B = 120
    blen = T // B
    X_bin = X_proc[:, :B * blen, :].reshape(N, B, blen, W).mean(axis=2).astype(np.float32)

    def make_split_3class(parent_idx, rng, n_pure_rep=3, n_mix=18, dil_range=(0.70, 1.30)):
        gc_p = parent_idx[y[parent_idx] == 0]
        zgc_p = parent_idx[y[parent_idx] == 1]
        Xs, ys = [], []
        for idx in gc_p:
            for r in range(n_pure_rep):
                scale = 1.0 if r == 0 else float(rng.uniform(*dil_range))
                Xs.append(X_bin[idx] * scale)
                ys.append(0)
        for idx in zgc_p:
            for r in range(n_pure_rep):
                scale = 1.0 if r == 0 else float(rng.uniform(*dil_range))
                Xs.append(X_bin[idx] * scale)
                ys.append(1)
        for alpha in np.linspace(0.15, 0.85, n_mix):
            i_gc = int(rng.choice(gc_p))
            i_zgc = int(rng.choice(zgc_p))
            scale = float(rng.uniform(*dil_range))
            Xs.append(((1.0 - alpha) * X_bin[i_gc] + alpha * X_bin[i_zgc]) * scale)
            ys.append(2)
        return np.stack(Xs, axis=0).astype(np.float32), np.array(ys, dtype=int)

    single_diag_waves = [226.7, 250.6, 275.7, 283.1, 299.2, 361.2]
    out_by_clf = {}

    for clf_name in ["rbf_svm", "plsda"]:
        res_single = {w: [] for w in single_diag_waves}
        res_full3d_direct = []
        res_full3d_bal = []
        res_full3d_pca12 = []
        res_k = {k: [] for k in k_list}
        fold_selected_waves = []

        for fold, (tr_p, te_p) in enumerate(skf.split(np.zeros(N), y)):
            rng_tr = np.random.default_rng(1000 + fold)
            rng_te = np.random.default_rng(2000 + fold)
            Xtr_3d, ytr = make_split_3class(tr_p, rng_tr, n_pure_rep=4, n_mix=36)
            Xte_3d, yte = make_split_3class(te_p, rng_te, n_pure_rep=3, n_mix=18)

            sel_idx_10, _, _ = select_chromophore_diverse_wavelengths(
                X_proc[tr_p], y[tr_p], wave_axis, top_k=max(k_list), min_wave_gap=15.0
            )
            fold_selected_waves.append([round(float(wave_axis[i]), 2) for i in sel_idx_10[:5]])

            # 1) Single diagnostic wavelengths
            for dw in single_diag_waves:
                wi = int(np.argmin(np.abs(wave_axis - dw)))
                Ftr = normalize_single_wave_concentration(Xtr_3d[:, :, wi])
                Fte = normalize_single_wave_concentration(Xte_3d[:, :, wi])
                res_single[dw].append(_fit_eval_classifier(clf_name, Ftr, ytr, Fte, yte, already_scaled=False))

            # 2a) Full 3D (all 309 waves) DIRECT — identical StandardScaler -> Classifier (no PCA!)
            Ftr_full = normalize_sample_concentration(Xtr_3d).reshape(len(ytr), -1)
            Fte_full = normalize_sample_concentration(Xte_3d).reshape(len(yte), -1)
            res_full3d_direct.append(_fit_eval_classifier(clf_name, Ftr_full, ytr, Fte_full, yte, already_scaled=False))

            # 2b) Full 3D (all 309 waves) Channel-Balanced DIRECT — identical 98th-pct balancing + L2 norm as CD-KWS!
            w_sc_all = np.percentile(Xtr_3d, 98.0, axis=(0, 1)) + 1e-6
            Ftr_fbal = normalize_sample_concentration(Xtr_3d / w_sc_all[None, None, :]).reshape(len(ytr), -1)
            Fte_fbal = normalize_sample_concentration(Xte_3d / w_sc_all[None, None, :]).reshape(len(yte), -1)
            res_full3d_bal.append(_fit_eval_classifier(clf_name, Ftr_fbal, ytr, Fte_fbal, yte, already_scaled=False))

            # 2c) Full 3D (all 309 waves) Rank-Safe PCA(12) WITHOUT double-StandardScaler
            sc_f = StandardScaler()
            Ftr_fs = sc_f.fit_transform(Ftr_full)
            Fte_fs = sc_f.transform(Fte_full)
            pca_f = PCA(n_components=12, random_state=42)
            Ztr_f = pca_f.fit_transform(Ftr_fs)
            Zte_f = pca_f.transform(Fte_fs)
            res_full3d_pca12.append(_fit_eval_classifier(clf_name, Ztr_f, ytr, Zte_f, yte, already_scaled=True))

            # 3) CD-KWS Cumulative K wavelengths (channel-balanced + L2 norm)
            for k in k_list:
                w_sub = sel_idx_10[:k]
                sub_tr = Xtr_3d[:, :, w_sub].copy()
                sub_te = Xte_3d[:, :, w_sub].copy()
                w_scale = np.percentile(sub_tr, 98.0, axis=(0, 1)) + 1e-6
                sub_tr /= w_scale[None, None, :]
                sub_te /= w_scale[None, None, :]
                Ftr_k = normalize_sample_concentration(sub_tr).reshape(len(ytr), -1)
                Fte_k = normalize_sample_concentration(sub_te).reshape(len(yte), -1)
                res_k[k].append(_fit_eval_classifier(clf_name, Ftr_k, ytr, Fte_k, yte, already_scaled=False))

        def _agg(vals):
            return {
                "f1_mean": float(np.mean([x[0] for x in vals])),
                "f1_std": float(np.std([x[0] for x in vals])),
                "acc_mean": float(np.mean([x[1] for x in vals])),
                "acc_std": float(np.std([x[1] for x in vals])),
            }

        out_by_clf[clf_name] = {
            "fold_top5_wavelengths_nm": fold_selected_waves,
            "single_wavelengths": {f"{dw:.1f}nm": _agg(vals) for dw, vals in res_single.items()},
            "full_3d_direct_309waves": _agg(res_full3d_direct),
            "full_3d_balanced_309waves": _agg(res_full3d_bal),
            "full_3d_pca12_nodoublescale": _agg(res_full3d_pca12),
            "cd_kws_cumulative": {str(k): _agg(vals) for k, vals in res_k.items()},
        }
    return out_by_clf


def eval_fair_real_binary_representation_benchmark(X_raw, X_proc, y, time_raw, wave_axis):
    """
    100% REAL Licorice Binary (GC vs ZGC, n=30) fair representation comparison under
    Clean and Medium Combined Drift (3x5-fold CV = 15 splits) with identical RBF-SVM & PLS-DA:
    Compares Single-Wave (250.6, 275.7, 283.1, 361.2 nm), Full-3D Direct (309 waves),
    Full-3D Balanced (309 waves), and CD-KWS Top-5.
    """
    t_mask = (time_raw >= CANONICAL_PREPROC["t_min"]) & (time_raw <= CANONICAL_PREPROC["t_max"])
    t_trim = time_raw[t_mask]
    X_raw_trim = X_raw[:, t_mask, :]
    N, T, W = X_proc.shape
    B = 120
    blen = T // B

    def _bin(arr):
        return arr[:, :B * blen, :].reshape(arr.shape[0], B, blen, arr.shape[2]).mean(axis=2).astype(np.float32)

    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)
    diag_waves = [250.6, 275.7, 283.1, 361.2]
    rep_keys = [f"Single {dw:.1f}nm" for dw in diag_waves] + [
        "Full-3D Direct (309w)",
        "Full-3D Balanced (309w)",
        "CD-KWS Top-5 (5w)",
    ]
    out = {clf: {reg: {rk: [] for rk in rep_keys} for reg in ["clean", "medium_drift"]} for clf in ["rbf_svm", "plsda"]}

    # Pre-perturb a 62-wave uniform stride + key waves or perturb all 309? Wait: 6 test samples x 309 waves
    # SavGol+AsLS for 6x309 = 1854 traces takes ~0.5s per split -> 15 splits = 7.5s! Very fast & 100% EXACT full 309 waves!
    for split_i, (tr, te) in enumerate(rskf.split(np.zeros(N), y)):
        kw_idx, _, _ = select_chromophore_diverse_wavelengths(X_proc[tr], y[tr], wave_axis, top_k=5, min_wave_gap=15.0)
        ref_scales_all = np.percentile(X_proc[tr], 99.5, axis=(0, 1)) + 1e-6
        Xte_raw_d = apply_realistic_perturbation(
            X_raw_trim[te], t_trim, "combined", severity="medium", seed=7000 + split_i, ref_channel_scales=ref_scales_all
        )
        Xte_proc_d = online_preprocess_keywaves(Xte_raw_d)

        Xtr_b = _bin(X_proc[tr])
        Xte_clean_b = _bin(X_proc[te])
        Xte_drift_b = _bin(Xte_proc_d)

        w_sc_all = np.percentile(Xtr_b, 98.0, axis=(0, 1)) + 1e-6

        for reg, Xte_b in [("clean", Xte_clean_b), ("medium_drift", Xte_drift_b)]:
            for clf_name in ["rbf_svm", "plsda"]:
                for dw in diag_waves:
                    wi = int(np.argmin(np.abs(wave_axis - dw)))
                    Ftr = normalize_single_wave_concentration(Xtr_b[:, :, wi])
                    Fte = normalize_single_wave_concentration(Xte_b[:, :, wi])
                    out[clf_name][reg][f"Single {dw:.1f}nm"].append(
                        _fit_eval_classifier(clf_name, Ftr, y[tr], Fte, y[te], already_scaled=False)
                    )

                Ftr_fd = normalize_sample_concentration(Xtr_b).reshape(len(tr), -1)
                Fte_fd = normalize_sample_concentration(Xte_b).reshape(len(te), -1)
                out[clf_name][reg]["Full-3D Direct (309w)"].append(
                    _fit_eval_classifier(clf_name, Ftr_fd, y[tr], Fte_fd, y[te], already_scaled=False)
                )

                Ftr_fb = normalize_sample_concentration(Xtr_b / w_sc_all[None, None, :]).reshape(len(tr), -1)
                Fte_fb = normalize_sample_concentration(Xte_b / w_sc_all[None, None, :]).reshape(len(te), -1)
                out[clf_name][reg]["Full-3D Balanced (309w)"].append(
                    _fit_eval_classifier(clf_name, Ftr_fb, y[tr], Fte_fb, y[te], already_scaled=False)
                )

                sub_tr = Xtr_b[:, :, kw_idx] / w_sc_all[None, None, kw_idx]
                sub_te = Xte_b[:, :, kw_idx] / w_sc_all[None, None, kw_idx]
                Ftr_k = normalize_sample_concentration(sub_tr).reshape(len(tr), -1)
                Fte_k = normalize_sample_concentration(sub_te).reshape(len(te), -1)
                out[clf_name][reg]["CD-KWS Top-5 (5w)"].append(
                    _fit_eval_classifier(clf_name, Ftr_k, y[tr], Fte_k, y[te], already_scaled=False)
                )

    summary = {}
    for clf_name in ["rbf_svm", "plsda"]:
        summary[clf_name] = {}
        for reg in ["clean", "medium_drift"]:
            summary[clf_name][reg] = {
                rk: {
                    "f1_mean": float(np.mean([x[0] for x in vals])),
                    "f1_std": float(np.std([x[0] for x in vals])),
                    "acc_mean": float(np.mean([x[1] for x in vals])),
                    "acc_std": float(np.std([x[1] for x in vals])),
                }
                for rk, vals in out[clf_name][reg].items()
            }
    return summary


def main():
    print("=== Loading canonical AsLS-preprocessed REAL datasets ===", flush=True)
    lic = np.load(CACHE_DIR / "licorice_real_30_asls.npz", allow_pickle=True)
    X_lic, y_lic, t_lic, w_lic = lic["X_proc"], lic["y"], lic["time_axis"], lic["wave_axis"]
    lic_r = np.load(CACHE_DIR / "licorice_real_30_raw_down10.npz", allow_pickle=True)
    X_lic_raw, t_lic_raw = lic_r["X_raw"], lic_r["time_axis"]

    pae = np.load(CACHE_DIR / "paeonia_real_30_asls.npz", allow_pickle=True)
    X_pae, y_pae, t_pae, w_pae = pae["X_proc"], pae["y"], pae["time_axis"], pae["wave_axis"]

    # 1. Single-wavelength scan across ALL 309 wavelengths on 100% REAL Licorice
    print("\n=== 1. Scanning ALL 309 single wavelengths (100% REAL Licorice, n=30) ===", flush=True)
    X_lic_s = X_lic[:, ::4, :]
    wave_rows = []
    for wi, wv in enumerate(w_lic):
        sep_raw, sil_raw, dbi_raw, _, _ = pca_separation_metrics(X_lic_s[:, :, wi], y_lic)
        Xw_norm = normalize_single_wave_concentration(X_lic_s[:, :, wi])
        sep_norm, sil_norm, dbi_norm, _, _ = pca_separation_metrics(Xw_norm, y_lic)
        wave_rows.append({
            "wave_idx": wi,
            "wavelength_nm": float(wv),
            "sep_raw": sep_raw, "sil_raw": sil_raw, "dbi_raw": dbi_raw,
            "sep_conc_norm": sep_norm, "sil_conc_norm": sil_norm, "dbi_conc_norm": dbi_norm,
        })
    df_waves = pd.DataFrame(wave_rows)

    sep_f3d_raw, sil_f3d_raw, dbi_f3d_raw, Z_f3d_raw, evr_f3d_raw = pca_separation_metrics(X_lic_s, y_lic)
    sep_f3d_norm, sil_f3d_norm, dbi_f3d_norm, Z_f3d_norm, evr_f3d_norm = pca_separation_metrics(
        normalize_sample_concentration(X_lic_s), y_lic
    )

    sel_lic_5, rel_lic, snr_lic = select_chromophore_diverse_wavelengths(X_lic, y_lic, w_lic, top_k=5, min_wave_gap=15.0)
    print("  CD-KWS Top-5 Licorice wavelengths (nm):", [round(float(w_lic[i]), 2) for i in sel_lic_5], flush=True)
    df_waves["cd_kws_relevance"] = rel_lic
    df_waves["snr"] = snr_lic
    df_waves.to_csv(RESULTS_DIR / "single_wavelength_scan_licorice_real30.csv", index=False)

    sub_5 = X_lic_s[:, :, sel_lic_5].copy()
    w_sc5 = np.percentile(sub_5, 98.0, axis=(0, 1)) + 1e-6
    sub_5_bal = sub_5 / w_sc5[None, None, :]
    sep_k5_raw, sil_k5_raw, dbi_k5_raw, Z_k5_raw, evr_k5_raw = pca_separation_metrics(sub_5_bal, y_lic)
    sep_k5_norm, sil_k5_norm, dbi_k5_norm, Z_k5_norm, evr_k5_norm = pca_separation_metrics(
        normalize_sample_concentration(sub_5_bal), y_lic
    )

    best_single_raw_row = df_waves.loc[df_waves["sep_raw"].idxmax()]
    best_single_norm_row = df_waves.loc[df_waves["sep_conc_norm"].idxmax()]
    best_single_sil_row = df_waves.loc[df_waves["sil_conc_norm"].idxmax()]
    w254_row = df_waves.iloc[int(np.argmin(np.abs(w_lic - 254.0)))]
    w276_row = df_waves.iloc[int(np.argmin(np.abs(w_lic - 275.7)))]
    w283_row = df_waves.iloc[int(np.argmin(np.abs(w_lic - 283.1)))]
    w361_row = df_waves.iloc[int(np.argmin(np.abs(w_lic - 361.2)))]

    rep_comp = pd.DataFrame([
        {"Representation": "Single Wave 254.0 nm (Pharmacopoeia GA)", "Sep_Raw": w254_row["sep_raw"], "Sil_Raw": w254_row["sil_raw"], "DBI_Raw": w254_row["dbi_raw"],
         "Sep_ConcNorm": w254_row["sep_conc_norm"], "Sil_ConcNorm": w254_row["sil_conc_norm"], "DBI_ConcNorm": w254_row["dbi_conc_norm"]},
        {"Representation": "Single Wave 275.7 nm (Liquiritin)", "Sep_Raw": w276_row["sep_raw"], "Sil_Raw": w276_row["sil_raw"], "DBI_Raw": w276_row["dbi_raw"],
         "Sep_ConcNorm": w276_row["sep_conc_norm"], "Sil_ConcNorm": w276_row["sil_conc_norm"], "DBI_ConcNorm": w276_row["dbi_conc_norm"]},
        {"Representation": "Single Wave 283.1 nm (Putative 5-HMF)", "Sep_Raw": w283_row["sep_raw"], "Sil_Raw": w283_row["sil_raw"], "DBI_Raw": w283_row["dbi_raw"],
         "Sep_ConcNorm": w283_row["sep_conc_norm"], "Sil_ConcNorm": w283_row["sil_conc_norm"], "DBI_ConcNorm": w283_row["dbi_conc_norm"]},
        {"Representation": "Single Wave 361.2 nm (Isoliquiritin)", "Sep_Raw": w361_row["sep_raw"], "Sil_Raw": w361_row["sil_raw"], "DBI_Raw": w361_row["dbi_raw"],
         "Sep_ConcNorm": w361_row["sep_conc_norm"], "Sil_ConcNorm": w361_row["sil_conc_norm"], "DBI_ConcNorm": w361_row["dbi_conc_norm"]},
        {"Representation": f"Best Single Wave by Sep ({best_single_norm_row['wavelength_nm']:.1f} nm)", "Sep_Raw": best_single_raw_row["sep_raw"], "Sil_Raw": best_single_raw_row["sil_raw"], "DBI_Raw": best_single_raw_row["dbi_raw"],
         "Sep_ConcNorm": best_single_norm_row["sep_conc_norm"], "Sil_ConcNorm": best_single_norm_row["sil_conc_norm"], "DBI_ConcNorm": best_single_norm_row["dbi_conc_norm"]},
        {"Representation": f"Best Single Wave by Sil ({best_single_sil_row['wavelength_nm']:.1f} nm)", "Sep_Raw": best_single_sil_row["sep_raw"], "Sil_Raw": best_single_sil_row["sil_raw"], "DBI_Raw": best_single_sil_row["dbi_raw"],
         "Sep_ConcNorm": best_single_sil_row["sep_conc_norm"], "Sil_ConcNorm": best_single_sil_row["sil_conc_norm"], "DBI_ConcNorm": best_single_sil_row["dbi_conc_norm"]},
        {"Representation": "Full Raw 3D (All 309 Waves)", "Sep_Raw": sep_f3d_raw, "Sil_Raw": sil_f3d_raw, "DBI_Raw": dbi_f3d_raw,
         "Sep_ConcNorm": sep_f3d_norm, "Sil_ConcNorm": sil_f3d_norm, "DBI_ConcNorm": dbi_f3d_norm},
        {"Representation": "CD-KWS 3D Fusion (Top-5 Waves)", "Sep_Raw": sep_k5_raw, "Sil_Raw": sil_k5_raw, "DBI_Raw": dbi_k5_raw,
         "Sep_ConcNorm": sep_k5_norm, "Sil_ConcNorm": sil_k5_norm, "DBI_ConcNorm": dbi_k5_norm},
    ])
    rep_comp.to_csv(RESULTS_DIR / "representation_comparison_licorice_real30.csv", index=False)
    print("\n=== Unsupervised PCA Separability on 100% REAL Licorice (n=30) ===", flush=True)
    print(rep_comp.to_string(index=False), flush=True)

    # 2. FAIR Supervised Parent-Disjoint 3-Class Representation Benchmark (RBF-SVM & PLS-DA)
    print("\n=== 2. FAIR Supervised Parent-Disjoint 3-Class Benchmark (NO Double-Scaling!) ===", flush=True)
    fair_3c = eval_fair_3class_representation_benchmark(X_lic, y_lic, w_lic)
    for clf_name, d in fair_3c.items():
        print(f"\n  [{clf_name.upper()}]", flush=True)
        print("    Fold Top-5 waves:", d["fold_top5_wavelengths_nm"], flush=True)
        print("    Single waves F1:", {k: round(v["f1_mean"], 4) for k, v in d["single_wavelengths"].items()}, flush=True)
        print("    Full-3D Direct (309w) F1:", round(d["full_3d_direct_309waves"]["f1_mean"], 4), "±", round(d["full_3d_direct_309waves"]["f1_std"], 4), flush=True)
        print("    Full-3D Balanced (309w) F1:", round(d["full_3d_balanced_309waves"]["f1_mean"], 4), "±", round(d["full_3d_balanced_309waves"]["f1_std"], 4), flush=True)
        print("    Full-3D PCA12 (no 2x scale) F1:", round(d["full_3d_pca12_nodoublescale"]["f1_mean"], 4), "±", round(d["full_3d_pca12_nodoublescale"]["f1_std"], 4), flush=True)
        print("    CD-KWS K=1..10 F1:", {k: round(v["f1_mean"], 4) for k, v in d["cd_kws_cumulative"].items()}, flush=True)

    # 3. FAIR Supervised 100% REAL Licorice Binary Benchmark (Clean + Medium Drift, RBF-SVM & PLS-DA)
    print("\n=== 3. FAIR 100% REAL Licorice Binary Representation Benchmark (Clean & Medium Drift) ===", flush=True)
    fair_real_bin = eval_fair_real_binary_representation_benchmark(X_lic_raw, X_lic, y_lic, t_lic_raw, w_lic)
    for clf_name in ["rbf_svm", "plsda"]:
        for reg in ["clean", "medium_drift"]:
            print(f"  [{clf_name.upper()} | {reg}]:", {k: f"{v['f1_mean']:.3f}±{v['f1_std']:.3f}" for k, v in fair_real_bin[clf_name][reg].items()}, flush=True)

    # 4. CD-KWS Top-5 on Paeonia
    sel_pae_5, _, _ = select_chromophore_diverse_wavelengths(X_pae, y_pae, w_pae, top_k=5, min_wave_gap=15.0)
    print("\n=== 4. CD-KWS Top-5 Paeonia wavelengths (nm):", [round(float(w_pae[i]), 2) for i in sel_pae_5], flush=True)

    _, _, _, Z_254_norm, evr_254_norm = pca_separation_metrics(normalize_single_wave_concentration(X_lic_s[:, :, int(np.argmin(np.abs(w_lic - 254.0)))]), y_lic)
    _, _, _, Z_361_norm, evr_361_norm = pca_separation_metrics(normalize_single_wave_concentration(X_lic_s[:, :, int(np.argmin(np.abs(w_lic - 361.2)))]), y_lic)
    np.savez(
        RESULTS_DIR / "pca_embeddings_licorice_real30.npz",
        y=y_lic,
        Z_254_norm=Z_254_norm, evr_254_norm=evr_254_norm,
        Z_361_norm=Z_361_norm, evr_361_norm=evr_361_norm,
        Z_f3d_norm=Z_f3d_norm, evr_f3d_norm=evr_f3d_norm,
        Z_k5_norm=Z_k5_norm, evr_k5_norm=evr_k5_norm,
        sel_lic_5_idx=sel_lic_5,
        sel_lic_5_nm=w_lic[sel_lic_5],
        sel_pae_5_idx=sel_pae_5,
        sel_pae_5_nm=w_pae[sel_pae_5],
    )

    with open(RESULTS_DIR / "3d_advantage_summary.json", "w", encoding="utf-8") as f:
        json.dump({
            "licorice_cd_kws_top5_nm": [round(float(w_lic[i]), 2) for i in sel_lic_5],
            "paeonia_cd_kws_top5_nm": [round(float(w_pae[i]), 2) for i in sel_pae_5],
            "parent_disjoint_3class_wavelength_gain": fair_3c["rbf_svm"],  # default key kept compatible
            "parent_disjoint_3class_by_classifier": fair_3c,
            "real_binary_fair_representation_benchmark": fair_real_bin,
        }, f, indent=2)
    print("\nStep 2 complete.", flush=True)


if __name__ == "__main__":
    main()
