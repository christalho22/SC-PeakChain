# -*- coding: utf-8 -*-
"""
Core library for Spectro-Chromatographic Peak-Chain Graph Neural Network (SC-PeakChain-GNN):
- Single canonical 3D HPLC-DAD preprocessing function shared identically between offline caching
  and online perturbed-test evaluation (Savitzky-Golay(9, 2) -> AsLS(lam=5e4, p=0.005, niter=10) -> clip>=0).
- Realistic multi-factor instrumental perturbations (anchored to real inter-column drift ranges).
- Cross-correlation RT alignment baseline (fitted strictly on training folds).
- SNR-adaptive peak extraction and disentangled SC-PeakChain graph construction
  (supporting independent ablation of node UV vectors, edge UV cosine similarity, Type 2 ratio
  edge features, and Type 2 anchor edge topology).
- SC-PeakChain-GINE architecture AND matched-capacity NodeOnlyPeakSetNet (0 message-passing layers)
  control for isolating the exact contribution of relational graph message passing.
- Signed Integrated Gradients and feature-masking sensitivity (Fidelity+) utilities.
"""

import math
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.linalg import solveh_banded
from scipy.signal import savgol_filter, find_peaks, peak_widths, correlate
from scipy.interpolate import interp1d

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GINEConv, global_max_pool
from torch_geometric.utils import softmax as pyg_softmax


# =============================================================================
# 0. Canonical Shared Constants (Imported directly by Scripts 01-05)
# =============================================================================
CANONICAL_PREPROC = {
    "t_min": 1.15,
    "t_max": 18.50,
    "savgol_win": 9,
    "savgol_poly": 2,
    "asls_lam": 5e4,
    "asls_p": 0.005,
    "asls_niter": 10,
}


def set_global_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =============================================================================
# 1. Single Canonical Analytical Preprocessing (SavGol(9,2) -> AsLS(10) -> clip>=0)
# =============================================================================
_ASLS_CACHE: Dict[Tuple[int, float], np.ndarray] = {}


def _get_asls_banded_penalty(L: int, lam: float = 5e4) -> np.ndarray:
    key = (L, float(lam))
    if key not in _ASLS_CACHE:
        ab = np.zeros((3, L), dtype=np.float64)
        diag0 = np.full(L, 6.0, dtype=np.float64)
        diag0[0] = diag0[-1] = 1.0
        diag0[1] = diag0[-2] = 5.0
        diag1 = np.full(L - 1, -4.0, dtype=np.float64)
        diag1[0] = diag1[-1] = -2.0
        diag2 = np.ones(L - 2, dtype=np.float64)
        ab[2, :] = lam * diag0
        ab[1, 1:] = lam * diag1
        ab[0, 2:] = lam * diag2
        _ASLS_CACHE[key] = ab
    return _ASLS_CACHE[key]


def baseline_asls_1d(
    y: np.ndarray,
    lam: float = CANONICAL_PREPROC["asls_lam"],
    p: float = CANONICAL_PREPROC["asls_p"],
    niter: int = CANONICAL_PREPROC["asls_niter"],
) -> np.ndarray:
    """Exact 2nd-difference AsLS baseline via symmetric positive-definite banded Cholesky solve."""
    y64 = np.asarray(y, dtype=np.float64)
    L = len(y64)
    ab_pen = _get_asls_banded_penalty(L, lam=lam)
    diag_base = ab_pen[2, :].copy()
    ab = ab_pen.copy()
    w = np.ones(L, dtype=np.float64)
    z = np.zeros_like(y64)
    for _ in range(niter):
        ab[2, :] = diag_base + w
        z = solveh_banded(ab, w * y64, lower=False, overwrite_ab=False, overwrite_b=True, check_finite=False)
        w = p * (y64 > z) + (1.0 - p) * (y64 <= z)
    return z.astype(np.float32)


def preprocess_3d_canonical(
    X_raw_trim: np.ndarray,
    lam: float = CANONICAL_PREPROC["asls_lam"],
    p: float = CANONICAL_PREPROC["asls_p"],
    niter: int = CANONICAL_PREPROC["asls_niter"],
    savgol_win: int = CANONICAL_PREPROC["savgol_win"],
    savgol_poly: int = CANONICAL_PREPROC["savgol_poly"],
    verbose: bool = False,
) -> np.ndarray:
    """
    Single canonical per-sample, per-wavelength preprocessing applied identically to BOTH:
      (a) offline clean 3D chromatograms [N, T, W] in Script 01, and
      (b) online clean/perturbed key-wavelength chromatograms [N, T, K] in Scripts 02-03.
    Exact operation order:
      1. Savitzky-Golay smoothing (window=9, polyorder=2) along retention time.
      2. Asymmetric Least Squares baseline estimation (lam=5e4, p=0.005, niter=10).
      3. Baseline subtraction and non-negative clipping max(sig_sm - base, 0).
    Because each (sample, wavelength) trace is processed independently, slicing channels
    before or after this function yields bit-for-bit identical outputs.
    """
    N, T, C = X_raw_trim.shape
    out = np.empty((N, T, C), dtype=np.float32)
    win = savgol_win if (savgol_win % 2 == 1 and savgol_win < T) else max(5, (T // 2) * 2 - 1)
    for i in range(N):
        for c in range(C):
            sig = X_raw_trim[i, :, c].astype(np.float64)
            sig_sm = savgol_filter(sig, window_length=win, polyorder=savgol_poly) if win >= 5 else sig
            base = baseline_asls_1d(sig_sm, lam=lam, p=p, niter=niter)
            out[i, :, c] = np.maximum(sig_sm - base, 0.0).astype(np.float32)
        if verbose and ((i + 1) % 5 == 0 or (i + 1) == N):
            print(f"  Canonical SavGol(9,2)->AsLS(10) preprocessed [{i+1:02d}/{N}]", flush=True)
    return out


def online_preprocess_keywaves(
    X_raw_kw: np.ndarray,
    lam: float = CANONICAL_PREPROC["asls_lam"],
    p: float = CANONICAL_PREPROC["asls_p"],
    niter: int = CANONICAL_PREPROC["asls_niter"],
    savgol_win: int = CANONICAL_PREPROC["savgol_win"],
    savgol_poly: int = CANONICAL_PREPROC["savgol_poly"],
) -> np.ndarray:
    """Direct wrapper around preprocess_3d_canonical guaranteeing exact offline/online equivalence."""
    return preprocess_3d_canonical(
        X_raw_kw, lam=lam, p=p, niter=niter, savgol_win=savgol_win, savgol_poly=savgol_poly, verbose=False
    )


# =============================================================================
# 2. Realistic Multi-Factor Instrumental Perturbations (Applied to RAW Curves)
# =============================================================================
PERTURB_LEVELS = {
    "low": {
        "rt_shift_min": 0.12,       # matches observed intra/inter-column shifts (+0.11 to +0.16 min for liquiritin)
        "rt_stretch": 0.006,        # ±0.6% gradient stretch
        "intensity_range": (0.90, 1.10),
        "noise_rel": 0.005,         # 0.5% of per-channel 99.5th pct signal
        "baseline_rel": 0.03,       # 3% quadratic + sinusoidal baseline drift
    },
    "medium": {
        "rt_shift_min": 0.25,       # matches observed inter-column shift (+0.27 min for isoliquiritin apioside)
        "rt_stretch": 0.015,        # ±1.5% gradient stretch
        "intensity_range": (0.78, 1.22),
        "noise_rel": 0.015,         # 1.5% Gaussian noise
        "baseline_rel": 0.06,       # 6% nonlinear baseline drift
    },
    "high": {
        "rt_shift_min": 0.45,       # severe column-aging / cross-method stress test
        "rt_stretch": 0.025,        # ±2.5% gradient stretch
        "intensity_range": (0.65, 1.35),
        "noise_rel": 0.030,         # 3.0% heavy detector noise
        "baseline_rel": 0.12,       # 12% severe nonlinear baseline drift
    },
}


def apply_realistic_perturbation(
    X_kw: np.ndarray,
    time_axis: np.ndarray,
    perturb_type: str,
    severity: str = "medium",
    seed: int = 42,
    ref_channel_scales: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Apply realistic instrumental perturbations to raw 3D array [N, T, C].
    perturb_type in:
      'none', 'rt_nonlinear', 'intensity', 'noise', 'baseline', 'combined', 'dilution'
    Note: Global sample-level random draws (RT warp, global intensity factor) depend only on
    sample index i when channels are perturbed jointly, whereas per-channel draws loop over C.
    """
    if perturb_type is None or perturb_type == "none":
        return X_kw.astype(np.float32, copy=True)

    rng = np.random.default_rng(seed)
    N, T, K = X_kw.shape
    t = np.asarray(time_axis, dtype=np.float32)
    t_norm = (t - t.min()) / (t.max() - t.min() + 1e-12)
    t_mid = float(np.mean(t))
    params = PERTURB_LEVELS[severity]

    if ref_channel_scales is None:
        ref_channel_scales = np.percentile(X_kw, 99.5, axis=(0, 1)) + 1e-6

    out = X_kw.astype(np.float32, copy=True)

    for i in range(N):
        x = out[i].copy()

        # 1) Nonlinear RT warping (global shift + affine stretch + sinusoidal column warping)
        if perturb_type in ("rt_nonlinear", "combined"):
            delta = float(rng.uniform(-params["rt_shift_min"], params["rt_shift_min"]))
            stretch = float(rng.uniform(1.0 - params["rt_stretch"], 1.0 + params["rt_stretch"]))
            sin_amp = float(rng.uniform(0.2, 0.5) * params["rt_shift_min"])
            phase = float(rng.uniform(0.0, 2.0 * np.pi))
            t_src = (t - t_mid) / stretch + t_mid - delta - sin_amp * np.sin(2.0 * np.pi * t_norm + phase)
            warped = np.empty_like(x)
            for k in range(K):
                f = interp1d(t, x[:, k], kind="linear", bounds_error=False, fill_value=0.0, assume_sorted=True)
                warped[:, k] = f(t_src).astype(np.float32)
            x = warped

        # 2) Wavelength-dependent intensity scaling (injection factor + per-wavelength lamp response jitter)
        if perturb_type in ("intensity", "combined"):
            lo, hi = params["intensity_range"]
            g_scale = float(rng.uniform(0.5 * (1.0 + lo), 0.5 * (1.0 + hi)))
            w_scales = rng.uniform(lo, hi, size=(K,)).astype(np.float32)
            x = x * (g_scale * w_scales)[None, :]

        # 2b) Pure global concentration/dilution scaling
        if perturb_type == "dilution":
            lo, hi = params["intensity_range"]
            g_scale = float(rng.uniform(lo, hi))
            x = x * g_scale

        # 3) Nonlinear baseline drift (linear + quadratic + sinusoidal)
        if perturb_type in ("baseline", "combined"):
            amp_rel = params["baseline_rel"]
            for k in range(K):
                amp = float(rng.uniform(0.5, 1.0) * amp_rel * ref_channel_scales[k])
                c_lin = float(rng.uniform(0.3, 1.0)) * t_norm
                c_quad = float(rng.uniform(0.3, 1.0)) * (t_norm ** 2)
                c_sin = 0.25 * np.sin(
                    2.0 * np.pi * float(rng.uniform(0.5, 1.5)) * t_norm + float(rng.uniform(0, 2 * np.pi))
                )
                drift = amp * (0.45 * c_lin + 0.40 * c_quad + 0.15 * (c_sin + 0.5))
                x[:, k] = x[:, k] + drift.astype(np.float32)

        # 4) Detector Gaussian noise
        if perturb_type in ("noise", "combined"):
            for k in range(K):
                sigma = float(params["noise_rel"] * ref_channel_scales[k])
                x[:, k] = x[:, k] + rng.normal(0.0, sigma, size=T).astype(np.float32)

        out[i] = x

    return out


# =============================================================================
# 3. Cross-Correlation Retention-Time Alignment (Fitted on Training Fold Only)
# =============================================================================
def align_chromatograms_xcorr(X_tr: np.ndarray, X_te: np.ndarray, max_shift_pts: int = 80):
    """Global cross-correlation RT alignment fitted ONLY to the training mean chromatogram."""
    ref_mean = X_tr.mean(axis=(0, 2))
    ref_mean = ref_mean - ref_mean.mean()

    def _align_batch(X):
        N, T_, K = X.shape
        out = np.zeros_like(X, dtype=np.float32)
        for i in range(N):
            sig = X[i].mean(axis=1)
            sig_c = sig - sig.mean()
            cc = correlate(sig_c, ref_mean, mode="full")
            lags = np.arange(-(T_ - 1), T_)
            valid = np.abs(lags) <= max_shift_pts
            best_lag = int(lags[valid][np.argmax(cc[valid])])
            if best_lag == 0:
                out[i] = X[i]
            elif best_lag > 0:
                out[i, :-best_lag, :] = X[i, best_lag:, :]
            else:
                sh = -best_lag
                out[i, sh:, :] = X[i, :-sh, :]
        return out

    return _align_batch(X_tr), _align_batch(X_te)


# =============================================================================
# 4. SNR-Adaptive Peak Extraction & Spectro-Chromatographic Graph Construction
# =============================================================================
def estimate_noise_mad(curve: np.ndarray) -> float:
    """Robust high-frequency noise estimation via 2nd-order finite difference MAD."""
    if len(curve) < 5:
        return 1e-6
    d2 = np.diff(curve, n=2)
    mad = float(np.median(np.abs(d2 - np.median(d2))))
    return max(mad * 1.4826 / math.sqrt(6.0), 1e-7)


def extract_peaks_adaptive(
    curve: np.ndarray,
    time_axis: np.ndarray,
    min_height_ratio: float = 0.04,
    min_prom_ratio: float = 0.025,
    snr_thresh: float = 6.0,
    min_distance: int = 10,
    max_peaks_per_wave: int = 20,
) -> List[Dict[str, float]]:
    """
    Noise-robust, locally baseline-subtracted chromatographic peak extraction.
    Computes net height, net area, FWHM width, and tailing asymmetry factor.
    """
    curve = np.asarray(curve, dtype=np.float64)
    t = np.asarray(time_axis, dtype=np.float64)
    t_span = float(t[-1] - t[0]) + 1e-12
    t_norm = (t - t[0]) / t_span

    max_val = float(np.max(curve))
    if max_val <= 1e-8:
        idx = int(np.argmax(curve))
        return [{
            "peak_idx": idx, "rt_min": float(t[idx]), "rt_norm": float(t_norm[idx]),
            "net_height": 0.0, "net_area": 0.0, "fwhm_norm": 0.0, "asymmetry": 1.0, "prominence": 0.0,
        }]

    noise_sigma = estimate_noise_mad(curve)
    h_thr = max(max_val * min_height_ratio, snr_thresh * noise_sigma, 1e-6)
    p_thr = max(max_val * min_prom_ratio, 0.75 * snr_thresh * noise_sigma, 1e-6)

    peaks, props = find_peaks(curve, height=h_thr, prominence=p_thr, distance=min_distance)
    if len(peaks) == 0:
        peaks, props = find_peaks(curve, height=max_val * 0.02, prominence=max_val * 0.01, distance=min_distance)
    if len(peaks) == 0:
        idx = int(np.argmax(curve))
        peaks = np.array([idx], dtype=int)
        props = {"prominences": np.array([max_val], dtype=np.float64)}

    proms = props.get("prominences", curve[peaks])
    if len(peaks) > max_peaks_per_wave:
        keep_ord = np.argsort(proms)[::-1][:max_peaks_per_wave]
        keep_ord = np.sort(keep_ord)
        peaks = peaks[keep_ord]
        proms = proms[keep_ord]

    try:
        w50, _, l50, r50 = peak_widths(curve, peaks, rel_height=0.50)
        _, _, l92, r92 = peak_widths(curve, peaks, rel_height=0.92)
    except Exception:
        l50 = np.maximum(peaks - 3, 0)
        r50 = np.minimum(peaks + 3, len(curve) - 1)
        l92 = np.maximum(peaks - 6, 0)
        r92 = np.minimum(peaks + 6, len(curve) - 1)

    dt = float(np.median(np.diff(t)))
    out = []
    for pk, pr, lf50, rt50, lf92, rt92 in zip(peaks, proms, l50, r50, l92, r92):
        li = max(0, int(np.floor(lf92)))
        ri = min(len(curve) - 1, int(np.ceil(rt92)))
        if ri <= li:
            ri = min(len(curve) - 1, li + 1)
        seg = curve[li:ri + 1]
        seg_t = t[li:ri + 1]
        local_base = np.linspace(seg[0], seg[-1], len(seg))
        net_seg = np.maximum(seg - local_base, 0.0)
        apex_rel = pk - li
        net_h = float(net_seg[apex_rel]) if 0 <= apex_rel < len(net_seg) else float(np.max(net_seg))
        net_a = float(np.trapezoid(net_seg, seg_t))
        fwhm_min = max((rt50 - lf50) * dt, dt)
        left_half = max((pk - lf50) * dt, 0.25 * dt)
        right_half = max((rt50 - pk) * dt, 0.25 * dt)
        asym = float(np.clip(right_half / left_half, 0.25, 4.0))
        out.append({
            "peak_idx": int(pk),
            "rt_min": float(t[pk]),
            "rt_norm": float(t_norm[pk]),
            "net_height": max(net_h, 0.0),
            "net_area": max(net_a, 0.0),
            "fwhm_norm": float(fwhm_min / t_span),
            "asymmetry": asym,
            "prominence": max(float(pr), 0.0),
        })
    out.sort(key=lambda d: d["rt_norm"])
    return out


def build_sc_peakchain_graph(
    sample_kw: np.ndarray,
    time_axis: np.ndarray,
    key_waves_nm: np.ndarray,
    label: float,
    sample_name: str,
    channel_scales: np.ndarray,
    coelute_tol_min: float = 0.16,
    anchor_top_m: int = 4,
    use_coelute_edges: bool = True,
    use_ratio_edges: bool = True,
    zero_ratio_edge_feats: bool = False,
    use_full_bipartite_legacy: bool = False,
    use_uv_node_feat: bool = True,
    use_uv_edge_cos: bool = True,
    is_regression: bool = False,
) -> Data:
    """
    Constructs a Spectro-Chromatographic Peak-Chain Graph (SC-PeakChain).

    Node features [N_nodes, 7 + K]:
      [rt_norm, wave_norm, log1p(h_bal), log1p(10*a_bal), log1p(rel_h), 10*fwhm_norm, log(asym), uv_vec(K)]
    Edge features [N_edges, 9]:
      [|ΔRT_norm|, signed_ΔRT_norm, Δλ_norm, log_h_ratio, log_a_ratio, uv_cos_sim, is_chain, is_coelute, is_ratio]

    Disentangled ablation flags:
      - use_uv_node_feat=False, use_uv_edge_cos=True  -> removes node UV vector while keeping edge UV cosine
      - use_uv_node_feat=True,  use_uv_edge_cos=False -> keeps node UV vector while zeroing edge UV cosine
      - zero_ratio_edge_feats=True, use_ratio_edges=True -> keeps Type 2 topology while zeroing log-ratio attrs on Type 2 edges
      - use_ratio_edges=False -> removes Type 2 anchor edges completely
    """
    order = np.argsort(key_waves_nm)
    waves = np.asarray(key_waves_nm, dtype=np.float32)[order]
    curves_raw = np.asarray(sample_kw, dtype=np.float32)[:, order]
    ch_sc = np.asarray(channel_scales, dtype=np.float32)[order] + 1e-6

    curves_bal = curves_raw / ch_sc[None, :]
    sample_energy = float(np.linalg.norm(curves_bal)) + 1e-6

    T, K = curves_bal.shape
    w_min, w_max = float(waves.min()), float(waves.max())
    w_span = max(w_max - w_min, 1.0)

    node_feats = []
    node_meta = []
    wave_node_ids: List[List[int]] = []
    anchor_node_ids: List[List[int]] = []
    cursor = 0

    for k in range(K):
        pks = extract_peaks_adaptive(curves_bal[:, k], time_axis)
        w_norm = float((waves[k] - w_min) / w_span)
        w_ids = []
        for p in pks:
            pk_idx = p["peak_idx"]
            sl = slice(max(0, pk_idx - 1), min(T, pk_idx + 2))
            uv_vec = curves_bal[sl, :].mean(axis=0).astype(np.float32)
            uv_norm = float(np.linalg.norm(uv_vec)) + 1e-8
            uv_unit_true = uv_vec / uv_norm
            uv_unit_node = uv_unit_true if use_uv_node_feat else np.zeros(K, dtype=np.float32)

            h_bal = p["net_height"]
            a_bal = p["net_area"]
            rel_h = float(h_bal / (sample_energy / math.sqrt(T) + 1e-6))

            feat = [
                p["rt_norm"],
                w_norm,
                math.log1p(max(h_bal, 0.0)),
                math.log1p(max(a_bal * 10.0, 0.0)),
                math.log1p(max(rel_h, 0.0)),
                p["fwhm_norm"] * 10.0,
                math.log(max(p["asymmetry"], 0.25)),
            ] + uv_unit_node.tolist()
            node_feats.append(feat)
            node_meta.append({
                "node_id": cursor,
                "wave_idx": k,
                "wave_nm": float(waves[k]),
                "wave_norm": w_norm,
                "rt_min": p["rt_min"],
                "rt_norm": p["rt_norm"],
                "net_height": h_bal,
                "net_area": a_bal,
                "uv_unit_true": uv_unit_true,
                "prominence": p["prominence"],
            })
            w_ids.append(cursor)
            cursor += 1
        wave_node_ids.append(w_ids)
        top_m = sorted(w_ids, key=lambda nid: node_meta[nid]["prominence"], reverse=True)[:anchor_top_m]
        anchor_node_ids.append(top_m)

    edge_pairs = []
    edge_attrs = []
    edge_types = []
    edge_set = set()

    def _add_edge(u: int, v: int, etype: int):
        if u == v or (u, v) in edge_set:
            return
        edge_set.add((u, v))
        mu, mv = node_meta[u], node_meta[v]
        drt = mv["rt_norm"] - mu["rt_norm"]
        dw = abs(mv["wave_norm"] - mu["wave_norm"])
        if zero_ratio_edge_feats and etype == 2:
            lh_ratio = 0.0
            la_ratio = 0.0
        else:
            lh_ratio = float(np.clip(math.log((mv["net_height"] + 1e-4) / (mu["net_height"] + 1e-4)), -6.0, 6.0))
            la_ratio = float(np.clip(math.log((mv["net_area"] + 1e-5) / (mu["net_area"] + 1e-5)), -6.0, 6.0))
        uv_cos = float(np.dot(mu["uv_unit_true"], mv["uv_unit_true"])) if use_uv_edge_cos else 0.0
        oh = [1.0 if etype == 0 else 0.0, 1.0 if etype == 1 else 0.0, 1.0 if etype == 2 else 0.0]
        edge_pairs.append([u, v])
        edge_attrs.append([abs(drt), drt, dw, lh_ratio, la_ratio, uv_cos] + oh)
        edge_types.append(etype)

    # Edge Type 0: Intra-wavelength Elution Chain
    for k in range(K):
        ids = wave_node_ids[k]
        for j in range(len(ids) - 1):
            _add_edge(ids[j], ids[j + 1], 0)
            _add_edge(ids[j + 1], ids[j], 0)

    if use_full_bipartite_legacy:
        for k in range(K - 1):
            for u in wave_node_ids[k]:
                for v in wave_node_ids[k + 1]:
                    _add_edge(u, v, 1)
                    _add_edge(v, u, 1)
    else:
        if use_coelute_edges:
            for k1 in range(K):
                for k2 in range(k1 + 1, K):
                    for u in wave_node_ids[k1]:
                        rt_u = node_meta[u]["rt_min"]
                        for v in wave_node_ids[k2]:
                            if abs(rt_u - node_meta[v]["rt_min"]) <= coelute_tol_min:
                                _add_edge(u, v, 1)
                                _add_edge(v, u, 1)

        if use_ratio_edges:
            for k1 in range(K):
                for k2 in range(k1 + 1, K):
                    for u in anchor_node_ids[k1]:
                        for v in anchor_node_ids[k2]:
                            if (u, v) not in edge_set:
                                _add_edge(u, v, 2)
                                _add_edge(v, u, 2)

    if not edge_pairs:
        edge_pairs = [[0, 0]]
        edge_attrs = [[0.0] * 9]
        edge_types = [0]

    x = torch.tensor(node_feats, dtype=torch.float32)
    edge_index = torch.tensor(edge_pairs, dtype=torch.long).t().contiguous()
    edge_attr = torch.tensor(edge_attrs, dtype=torch.float32)
    y_t = torch.tensor([label], dtype=torch.float32 if is_regression else torch.long)

    return Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=y_t,
        sample_name=sample_name,
        num_nodes=x.size(0),
        node_rt_min=torch.tensor([m["rt_min"] for m in node_meta], dtype=torch.float32),
        node_wave_nm=torch.tensor([m["wave_nm"] for m in node_meta], dtype=torch.float32),
        node_net_height=torch.tensor([m["net_height"] for m in node_meta], dtype=torch.float32),
        node_net_area=torch.tensor([m["net_area"] for m in node_meta], dtype=torch.float32),
        edge_type=torch.tensor(edge_types, dtype=torch.long),
    )


# =============================================================================
# 5. SC-PeakChain-GINE & Matched-Capacity Node-Only Peak-Set Control (DeepSets)
# =============================================================================
class SCPeakChainGINE(nn.Module):
    def __init__(
        self,
        in_dim: int,
        edge_dim: int = 9,
        hidden_dim: int = 64,
        out_dim: int = 2,
        dropout: float = 0.20,
        edge_drop_prob: float = 0.05,
        alpha_res: float = 0.15,
    ):
        super().__init__()
        self.dropout = dropout
        self.edge_drop_prob = edge_drop_prob
        self.alpha_res = alpha_res

        self.node_enc = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.edge_enc = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(3):
            mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.convs.append(GINEConv(mlp, edge_dim=hidden_dim))
            self.norms.append(nn.LayerNorm(hidden_dim))

        self.att_gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def _drop_edges(self, edge_index, edge_attr):
        if (not self.training) or self.edge_drop_prob <= 0 or edge_index.size(1) <= 2:
            return edge_index, edge_attr
        keep = torch.rand(edge_index.size(1), device=edge_index.device) > self.edge_drop_prob
        if keep.sum() < 2:
            keep[:2] = True
        return edge_index[:, keep], edge_attr[keep]

    def forward(self, x, edge_index, edge_attr, batch, return_attention: bool = False):
        h0 = self.node_enc(x)
        e_emb = self.edge_enc(edge_attr)
        h = h0
        for conv, norm in zip(self.convs, self.norms):
            ei, ee = self._drop_edges(edge_index, e_emb)
            out = conv(h, ei, ee)
            out = norm(out)
            out = F.gelu(out)
            out = F.dropout(out, p=self.dropout, training=self.training)
            h = (1.0 - self.alpha_res) * (h + out) + self.alpha_res * h0

        att_logits = self.att_gate(h).squeeze(-1)
        att_weights = pyg_softmax(att_logits, batch)
        n_graphs = int(batch.max().item()) + 1
        att_pool = torch.zeros((n_graphs, h.size(1)), device=h.device, dtype=h.dtype)
        att_pool.index_add_(0, batch, h * att_weights.unsqueeze(-1))
        max_pool = global_max_pool(h, batch)
        g_emb = torch.cat([att_pool, max_pool], dim=-1)
        logits = self.head(g_emb)
        if return_attention:
            return logits, att_weights, h
        return logits


class NodeOnlyPeakSetNet(nn.Module):
    """
    Matched-capacity Node-Only DeepSets control (Zaheer et al., 2017):
    Uses the EXACT same node encoder, 3 residual node-wise MLP layers, LayerNorm, GELU,
    initial residual alpha_res=0.15, gated attention pooling, max pooling, and MLP head
    as SCPeakChainGINE, but performs ZERO message passing over edges (ignores edge_index & edge_attr).
    Directly isolates whether relational graph edges and message passing add value over
    an unordered set of peak nodes with UV attributes.
    """
    def __init__(
        self,
        in_dim: int,
        edge_dim: int = 9,
        hidden_dim: int = 64,
        out_dim: int = 2,
        dropout: float = 0.20,
        alpha_res: float = 0.15,
    ):
        super().__init__()
        self.dropout = dropout
        self.alpha_res = alpha_res

        self.node_enc = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(3):
            mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.blocks.append(mlp)
            self.norms.append(nn.LayerNorm(hidden_dim))

        self.att_gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x, edge_index, edge_attr, batch, return_attention: bool = False):
        h0 = self.node_enc(x)
        h = h0
        for blk, norm in zip(self.blocks, self.norms):
            out = blk(h)
            out = norm(out)
            out = F.gelu(out)
            out = F.dropout(out, p=self.dropout, training=self.training)
            h = (1.0 - self.alpha_res) * (h + out) + self.alpha_res * h0

        att_logits = self.att_gate(h).squeeze(-1)
        att_weights = pyg_softmax(att_logits, batch)
        n_graphs = int(batch.max().item()) + 1
        att_pool = torch.zeros((n_graphs, h.size(1)), device=h.device, dtype=h.dtype)
        att_pool.index_add_(0, batch, h * att_weights.unsqueeze(-1))
        max_pool = global_max_pool(h, batch)
        g_emb = torch.cat([att_pool, max_pool], dim=-1)
        logits = self.head(g_emb)
        if return_attention:
            return logits, att_weights, h
        return logits


class NodeEdgeMatchedNet(nn.Module):
    """
    Parameter-matched Node + Edge (0 Message Passing) control (~50.6k params at hidden_dim=56):
      - Node stream: 3 node-wise residual MLP blocks + gated attention & max pooling (0 MP).
      - Edge stream: Independent edge encoder + 1 edge-wise residual block + gated attention &
        max pooling over all explicit pairwise edge attributes (0 node-to-node message passing).
      - Gated additive fusion into identical classification head.
    """
    def __init__(
        self,
        in_dim: int,
        edge_dim: int = 9,
        hidden_dim: int = 56,
        out_dim: int = 2,
        dropout: float = 0.20,
        edge_drop_prob: float = 0.05,
        alpha_res: float = 0.15,
    ):
        super().__init__()
        self.dropout = dropout
        self.edge_drop_prob = edge_drop_prob
        self.alpha_res = alpha_res
        H = hidden_dim

        self.node_enc = nn.Sequential(nn.Linear(in_dim, H), nn.LayerNorm(H), nn.GELU())
        self.node_blocks = nn.ModuleList([
            nn.Sequential(nn.Linear(H, H), nn.LayerNorm(H), nn.GELU(), nn.Linear(H, H))
            for _ in range(3)
        ])
        self.node_norms = nn.ModuleList([nn.LayerNorm(H) for _ in range(3)])
        self.node_att = nn.Sequential(nn.Linear(H, H // 2), nn.Tanh(), nn.Linear(H // 2, 1))

        self.edge_enc = nn.Sequential(nn.Linear(edge_dim, H), nn.LayerNorm(H), nn.GELU())
        self.edge_block = nn.Sequential(nn.Linear(H, H), nn.LayerNorm(H), nn.GELU(), nn.Linear(H, H))
        self.edge_norm = nn.LayerNorm(H)
        self.edge_att = nn.Sequential(nn.Linear(H, H // 2), nn.Tanh(), nn.Linear(H // 2, 1))

        self.edge_proj = nn.Sequential(nn.Linear(H * 2, H * 2), nn.LayerNorm(H * 2), nn.GELU())
        self.gate_alpha = nn.Parameter(torch.tensor(0.5))
        self.head = nn.Sequential(
            nn.Linear(H * 2, H), nn.LayerNorm(H), nn.GELU(), nn.Dropout(dropout), nn.Linear(H, out_dim)
        )

    def forward(self, x, edge_index, edge_attr, batch):
        n_graphs = int(batch.max().item()) + 1
        h0 = self.node_enc(x)
        h = h0
        for blk, norm in zip(self.node_blocks, self.node_norms):
            out = F.dropout(F.gelu(norm(blk(h))), p=self.dropout, training=self.training)
            h = (1.0 - self.alpha_res) * (h + out) + self.alpha_res * h0
        nw = pyg_softmax(self.node_att(h).squeeze(-1), batch)
        na = torch.zeros((n_graphs, h.size(1)), device=h.device, dtype=h.dtype)
        na.index_add_(0, batch, h * nw.unsqueeze(-1))
        nm = global_max_pool(h, batch)
        g_node = torch.cat([na, nm], dim=-1)

        eb = batch[edge_index[0]]
        if self.training and self.edge_drop_prob > 0 and edge_attr.size(0) > 2:
            keep = torch.rand(edge_attr.size(0), device=edge_attr.device) > self.edge_drop_prob
            for gid in range(n_graphs):
                gm = (eb == gid)
                if gm.any() and not (keep & gm).any():
                    keep[torch.where(gm)[0][0]] = True
            ea, eb = edge_attr[keep], eb[keep]
        else:
            ea = edge_attr

        e0 = self.edge_enc(ea)
        eout = F.dropout(F.gelu(self.edge_norm(self.edge_block(e0))), p=self.dropout, training=self.training)
        e = (1.0 - self.alpha_res) * (e0 + eout) + self.alpha_res * e0
        ew = pyg_softmax(self.edge_att(e).squeeze(-1), eb)
        ea_p = torch.zeros((n_graphs, e.size(1)), device=e.device, dtype=e.dtype)
        ea_p.index_add_(0, eb, e * ew.unsqueeze(-1))
        em_p = global_max_pool(e, eb, size=n_graphs)
        g_edge = self.edge_proj(torch.cat([ea_p, em_p], dim=-1))

        return self.head(g_node + torch.sigmoid(self.gate_alpha) * g_edge)


class NodeEdgeNoMPNet(nn.Module):
    """Wide Node + Edge (0 MP) concatenation control (~81.9k params at hidden_dim=64)."""
    def __init__(
        self,
        in_dim: int,
        edge_dim: int = 9,
        hidden_dim: int = 64,
        out_dim: int = 2,
        dropout: float = 0.20,
        edge_drop_prob: float = 0.05,
        alpha_res: float = 0.15,
    ):
        super().__init__()
        self.dropout = dropout
        self.edge_drop_prob = edge_drop_prob
        self.alpha_res = alpha_res
        H = hidden_dim

        self.node_enc = nn.Sequential(nn.Linear(in_dim, H), nn.LayerNorm(H), nn.GELU())
        self.node_blocks = nn.ModuleList([
            nn.Sequential(nn.Linear(H, H), nn.LayerNorm(H), nn.GELU(), nn.Linear(H, H))
            for _ in range(3)
        ])
        self.node_norms = nn.ModuleList([nn.LayerNorm(H) for _ in range(3)])
        self.node_att = nn.Sequential(nn.Linear(H, H // 2), nn.Tanh(), nn.Linear(H // 2, 1))

        self.edge_enc = nn.Sequential(nn.Linear(edge_dim, H), nn.LayerNorm(H), nn.GELU())
        self.edge_block = nn.Sequential(nn.Linear(H, H), nn.LayerNorm(H), nn.GELU(), nn.Linear(H, H))
        self.edge_norm = nn.LayerNorm(H)
        self.edge_att = nn.Sequential(nn.Linear(H, H // 2), nn.Tanh(), nn.Linear(H // 2, 1))

        self.fuse = nn.Sequential(nn.Linear(H * 4, H * 2), nn.LayerNorm(H * 2), nn.GELU(), nn.Dropout(dropout))
        self.head = nn.Sequential(nn.Linear(H * 2, H), nn.LayerNorm(H), nn.GELU(), nn.Dropout(dropout), nn.Linear(H, out_dim))

    def forward(self, x, edge_index, edge_attr, batch):
        n_graphs = int(batch.max().item()) + 1
        h0 = self.node_enc(x)
        h = h0
        for blk, norm in zip(self.node_blocks, self.node_norms):
            out = F.dropout(F.gelu(norm(blk(h))), p=self.dropout, training=self.training)
            h = (1.0 - self.alpha_res) * (h + out) + self.alpha_res * h0
        nw = pyg_softmax(self.node_att(h).squeeze(-1), batch)
        na = torch.zeros((n_graphs, h.size(1)), device=h.device, dtype=h.dtype)
        na.index_add_(0, batch, h * nw.unsqueeze(-1))
        nm = global_max_pool(h, batch)
        g_node = torch.cat([na, nm], dim=-1)

        eb = batch[edge_index[0]]
        if self.training and self.edge_drop_prob > 0 and edge_attr.size(0) > 2:
            keep = torch.rand(edge_attr.size(0), device=edge_attr.device) > self.edge_drop_prob
            for gid in range(n_graphs):
                gm = (eb == gid)
                if gm.any() and not (keep & gm).any():
                    keep[torch.where(gm)[0][0]] = True
            ea, eb = edge_attr[keep], eb[keep]
        else:
            ea = edge_attr

        e0 = self.edge_enc(ea)
        eout = F.dropout(F.gelu(self.edge_norm(self.edge_block(e0))), p=self.dropout, training=self.training)
        e = (1.0 - self.alpha_res) * (e0 + eout) + self.alpha_res * e0
        ew = pyg_softmax(self.edge_att(e).squeeze(-1), eb)
        ea_p = torch.zeros((n_graphs, e.size(1)), device=e.device, dtype=e.dtype)
        ea_p.index_add_(0, eb, e * ew.unsqueeze(-1))
        em_p = global_max_pool(e, eb, size=n_graphs)
        g_edge = torch.cat([ea_p, em_p], dim=-1)

        return self.head(self.fuse(torch.cat([g_node, g_edge], dim=-1)))


# =============================================================================
# 6. Signed Integrated Gradients + Feature-Masking Sensitivity (Fidelity+)
# =============================================================================
def signed_integrated_gradients_graph(
    model: nn.Module,
    graph: Data,
    target_class: int,
    steps: int = 32,
    device: str = "cpu",
) -> Dict[str, np.ndarray]:
    """
    Computes Signed Integrated Gradients (Sundararajan et al., 2017) from a zero-vector baseline
    (x_base = 0, e_base = 0) along 32 Riemann steps for both node and edge attributes, together
    with native gated-attention weights.
    """
    model.eval()
    g = graph.clone().to(device)
    batch = torch.zeros(g.num_nodes, dtype=torch.long, device=device)

    with torch.no_grad():
        logits, att_w, _ = model(g.x, g.edge_index, g.edge_attr, batch, return_attention=True)
        probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
        pred_cls = int(torch.argmax(logits, dim=-1).item())
        att_np = att_w.cpu().numpy()

    x_base = torch.zeros_like(g.x)
    e_base = torch.zeros_like(g.edge_attr)
    grad_x_sum = torch.zeros_like(g.x)
    grad_e_sum = torch.zeros_like(g.edge_attr)

    for alpha in torch.linspace(1.0 / steps, 1.0, steps, device=device):
        x_s = (x_base + alpha * (g.x - x_base)).detach().requires_grad_(True)
        e_s = (e_base + alpha * (g.edge_attr - e_base)).detach().requires_grad_(True)
        out = model(x_s, g.edge_index, e_s, batch)
        score = out[0, target_class]
        model.zero_grad(set_to_none=True)
        score.backward()
        grad_x_sum += x_s.grad.detach()
        if e_s.grad is not None:
            grad_e_sum += e_s.grad.detach()

    ig_x = ((g.x - x_base) * (grad_x_sum / steps)).detach().cpu().numpy()
    ig_e = ((g.edge_attr - e_base) * (grad_e_sum / steps)).detach().cpu().numpy()

    return {
        "probs": probs,
        "pred_class": pred_cls,
        "attention": att_np,
        "node_signed_ig": ig_x.sum(axis=1),
        "node_abs_ig": np.abs(ig_x).sum(axis=1),
        "edge_signed_ig": ig_e.sum(axis=1),
        "edge_abs_ig": np.abs(ig_e).sum(axis=1),
    }


def evaluate_fidelity_curves(
    model: nn.Module,
    graphs: List[Data],
    node_scores_list: List[np.ndarray],
    k_fracs=(0.0, 0.05, 0.10, 0.20, 0.30, 0.50),
    n_rand_trials: int = 10,
    device: str = "cpu",
):
    """
    Feature-masking sensitivity (Fidelity+): progressively masks Top-k% attributed peak nodes
    (zeroing intensity/area/shape/UV node features x[:, 2:] and incident edge ratio/UV attributes
    edge_attr[:, 3:6]) versus masking the same fraction of random nodes (averaged over 10 random trials).
    """
    model.eval()
    rng = np.random.default_rng(42)
    results = []

    for frac in k_fracs:
        probs_top, acc_top = [], []
        probs_rand, acc_rand = [], []
        for g, scores in zip(graphs, node_scores_list):
            y_true = int(g.y.item())
            n_nodes = g.num_nodes
            m_mask = int(round(frac * n_nodes))
            order = np.argsort(scores)[::-1].copy()

            def _eval_masked(mask_ids):
                gm = g.clone().to(device)
                if len(mask_ids) > 0:
                    mask_arr = np.asarray(mask_ids, dtype=np.int64).copy()
                    mask_t = torch.from_numpy(mask_arr).to(device=device, dtype=torch.long)
                    gm.x[mask_t, 2:] = 0.0
                    src = gm.edge_index[0].cpu().numpy()
                    dst = gm.edge_index[1].cpu().numpy()
                    inc = np.isin(src, mask_arr) | np.isin(dst, mask_arr)
                    if inc.any():
                        inc_t = torch.from_numpy(inc.copy()).to(device=device, dtype=torch.bool)
                        gm.edge_attr[inc_t, 3:6] = 0.0
                batch = torch.zeros(gm.num_nodes, dtype=torch.long, device=device)
                with torch.no_grad():
                    logits = model(gm.x, gm.edge_index, gm.edge_attr, batch)
                    p = torch.softmax(logits, dim=-1)[0].cpu().numpy()
                return float(p[y_true]), int(np.argmax(p) == y_true)

            pt, at = _eval_masked(order[:m_mask])
            probs_top.append(pt)
            acc_top.append(at)

            pr_list, ar_list = [], []
            for _ in range(n_rand_trials if m_mask > 0 else 1):
                r_ids = rng.choice(n_nodes, size=m_mask, replace=False) if m_mask > 0 else []
                pr, ar = _eval_masked(r_ids)
                pr_list.append(pr)
                ar_list.append(ar)
            probs_rand.append(float(np.mean(pr_list)))
            acc_rand.append(float(np.mean(ar_list)))

        results.append({
            "mask_fraction": float(frac),
            "n_rand_trials": int(n_rand_trials),
            "top_masked_prob_mean": float(np.mean(probs_top)),
            "top_masked_acc_mean": float(np.mean(acc_top)),
            "rand_masked_prob_mean": float(np.mean(probs_rand)),
            "rand_masked_acc_mean": float(np.mean(acc_rand)),
        })
    return results
