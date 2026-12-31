# -*- coding: utf-8 -*-
"""
Step 3: Unified, Zero-Leakage Experimental Suite for Food Chemistry Substantial Revision
---------------------------------------------------------------------------------------
All primary licorice studies share the EXACT SAME RepeatedStratifiedKFold(5x3 = 15 splits),
EXACT SAME training seeds (42 + split_i), and EXACT SAME perturbed raw test instances,
guaranteeing 100.0% numerical consistency across the Main Benchmark, 5-Type Perturbation
Matrix, P1 Controls, Marker-Ablated Challenge, Disentangled Ablation, Paired Statistical
Tests, and Out-of-Fold Explainability.

Studies:
  1: Unified Primary Licorice Benchmark (GC vs ZGC, n=30, 3x5-fold CV = 15 splits):
     - Evaluates 14 models including P1 Simple-Peak Controls (Single-Peak P02, Peak-Ratio P02/P23,
       24-Peak Area + L2-LR), Standard Chemometrics/CNNs, Matched-Capacity Node-Only Peak-Set
       (0 Message-Passing Layers), and Full SC-PeakChain-GNN.
     - Covers Clean, Dilution (±40%), AND the FULL 5-Type x 3-Severity Perturbation Matrix
       (Nonlinear RT, Intensity, Noise, Baseline, Combined x Low/Medium/High).
     - Computes exact paired Wilcoxon signed-rank tests, Win/Tie/Loss counts, pooled OOF accuracy,
       and exact McNemar's tests on both Medium and High Combined Drift.
     - Collects OOF Signed IG, Attention, Feature-Masking Sensitivity (10 random trials),
       and Per-Sample Graph Structural Audit (P01/P02 detection & P02-P23 edge counts) on Repeat 1.
  2: P1 Marker-Ablated Challenge (RT >= 2.00 min, completely removing P01 & P02):
     - Same 15 splits & perturbation instances across Clean, Dilution ±40%, Medium & High Drift.
     - Compares 22-Peak LR, PLS-DA, SVM-RBF, 1D-CNN (Aligned), Node-Only Peak-Set, and SC-PeakChain-GNN.
  3: Disentangled 10-Variant Architecture Ablation (on EXACT SAME 15 splits & Medium/High Combined Drift):
     - Separates Message Passing (Node-Only vs GINEConv), Node UV vs Edge UV Cosine,
       Type 2 Ratio Features vs Type 2 Anchor Topology, Intra-Chain Only, Single-Wave Chain, and Legacy Bipartite.
  4: Supplementary Study S1 — Cross-Dataset Validation with Model Retraining on Real Paeonia (BS vs CS, n=30):
     - Clean, Medium Combined Drift, High Combined Drift + Single-Peak P13 / 16-Peak LR / Node-Only controls + paired stats.
  5: Supplementary Study S2 — Parent-Disjoint Simulated Spectral Mixing Coefficient Tracking (alpha in [0, 1]):
     - Reports BOTH fold-mean ± SD AND pooled out-of-fold R^2, RMSEP, MAE, plus 3-class confusion matrices.
"""

import sys
import json
import time
import math
import argparse
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, binomtest

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader as TorchLoader
from torch_geometric.loader import DataLoader as PyGLoader

from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC, SVR
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    cohen_kappa_score,
    roc_auc_score,
    confusion_matrix,
    r2_score,
    mean_squared_error,
    mean_absolute_error,
)

warnings.filterwarnings("ignore")

SRC_DIR = Path(__file__).resolve().parent
BASE_DIR = SRC_DIR.parent
CACHE_DIR = BASE_DIR / "cache"
RESULTS_DIR = BASE_DIR / "results"
sys.path.insert(0, str(SRC_DIR))

from sc_peakchain_core import (
    CANONICAL_PREPROC,
    PERTURB_LEVELS,
    set_global_seed,
    online_preprocess_keywaves,
    apply_realistic_perturbation,
    align_chromatograms_xcorr,
    build_sc_peakchain_graph,
    SCPeakChainGINE,
    NodeOnlyPeakSetNet,
    signed_integrated_gradients_graph,
    evaluate_fidelity_curves,
)
import importlib.util
_spec2 = importlib.util.spec_from_file_location("mod02", str(SRC_DIR / "02_3d_advantage_and_keywave_benchmark.py"))
_mod02 = importlib.util.module_from_spec(_spec2)
_spec2.loader.exec_module(_mod02)
select_chromophore_diverse_wavelengths = _mod02.select_chromophore_diverse_wavelengths

DEVICE = "cpu"


# =============================================================================
# Baseline Deep Learning Architectures
# =============================================================================
class Baseline1DCNN(nn.Module):
    def __init__(self, in_ch: int, out_dim: int = 2, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, 24, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(24),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(24, 48, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(48),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(48, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(4),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(64 * 4, 48),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(48, out_dim),
        )

    def forward(self, x):
        return self.head(self.net(x))


class Baseline2DCNN(nn.Module):
    def __init__(self, out_dim: int = 2, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=(7, 3), stride=(2, 1), padding=(3, 1)),
            nn.BatchNorm2d(16),
            nn.GELU(),
            nn.MaxPool2d((2, 1)),
            nn.Conv2d(16, 32, kernel_size=(5, 3), stride=(2, 1), padding=(2, 1)),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 3)),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(32 * 4 * 3, 48),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(48, out_dim),
        )

    def forward(self, x):
        return self.head(self.net(x))


class BaselineMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 2, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, out_dim),
        )

    def forward(self, x):
        return self.net(x)


# =============================================================================
# Feature Preparation & Simple-Peak Control Helpers (Strictly Zero-Leakage)
# =============================================================================
def balance_channels(X_tr: np.ndarray, X_te: np.ndarray):
    ch_sc = np.percentile(X_tr, 98.0, axis=(0, 1)) + 1e-6
    return (X_tr / ch_sc[None, None, :]).astype(np.float32), (X_te / ch_sc[None, None, :]).astype(np.float32), ch_sc


def to_binned_flat(X_kw_bal: np.ndarray, n_bins: int = 120, l2_norm_sample: bool = False) -> np.ndarray:
    N, T, K = X_kw_bal.shape
    blen = max(1, T // n_bins)
    eff_bins = T // blen
    Xb = X_kw_bal[:, :eff_bins * blen, :].reshape(N, eff_bins, blen, K).mean(axis=2)
    flat = Xb.reshape(N, -1).astype(np.float32)
    if l2_norm_sample:
        flat = flat / (np.linalg.norm(flat, axis=1, keepdims=True) + 1e-8)
    return flat


def in_fold_train_mixup_only(X_tr: np.ndarray, y_tr: np.ndarray, target_per_class: int = 36, seed: int = 42):
    rng = np.random.default_rng(seed)
    Xs, ys = [], []
    for c in np.unique(y_tr):
        xc = X_tr[y_tr == c]
        Xs.append(xc)
        ys.append(np.full(len(xc), c, dtype=int))
        n_need = max(0, target_per_class - len(xc))
        if n_need > 0 and len(xc) >= 2:
            syn = []
            for _ in range(n_need):
                idx = rng.choice(len(xc), size=2, replace=False)
                lam = float(rng.uniform(0.25, 0.75))
                syn.append((lam * xc[idx[0]] + (1.0 - lam) * xc[idx[1]]).astype(np.float32))
            Xs.append(np.stack(syn, axis=0))
            ys.append(np.full(n_need, c, dtype=int))
    return np.concatenate(Xs, axis=0), np.concatenate(ys, axis=0)


def integrate_fixed_peak_table(X_3d: np.ndarray, time_axis: np.ndarray, wave_axis: np.ndarray, peak_defs: List[Tuple[float, float]], half_win: float = 0.12) -> np.ndarray:
    """
    Integrates local baseline-subtracted areas in fixed ±half_win min windows around
    reference peak RTs at each peak's characteristic Quant_Wave_nm.
    peak_defs: list of (rt_min, quant_wave_nm).
    Returns [N, n_peaks] array of net peak areas (AU*min).
    """
    N = X_3d.shape[0]
    P = len(peak_defs)
    areas = np.zeros((N, P), dtype=np.float32)
    for j, (rt_c, qw) in enumerate(peak_defs):
        w_idx = int(np.argmin(np.abs(wave_axis - qw)))
        win_m = (time_axis >= rt_c - half_win) & (time_axis <= rt_c + half_win)
        if win_m.sum() < 3:
            continue
        t_win = time_axis[win_m]
        for i in range(N):
            seg = X_3d[i, win_m, w_idx]
            local_base = np.linspace(seg[0], seg[-1], len(seg))
            net_seg = np.maximum(seg - local_base, 0.0)
            areas[i, j] = float(np.trapezoid(net_seg, t_win))
    return areas


def fit_eval_1d_threshold(s_tr: np.ndarray, y_tr: np.ndarray, s_te: np.ndarray, y_te: np.ndarray):
    """
    Strictly fold-internal 1D threshold classifier (midpoint of class medians + orientation sign
    learned ONLY on training fold, zero leakage).
    """
    m0 = float(np.median(s_tr[y_tr == 0]))
    m1 = float(np.median(s_tr[y_tr == 1]))
    direction = 1.0 if m1 >= m0 else -1.0
    # Optimize threshold on training fold over midpoints of sorted values (maximizing balanced accuracy, tie-break closest to midpoint of class medians)
    s_tr_d = direction * s_tr
    s_te_d = direction * s_te
    mid_med = 0.5 * (float(np.median(s_tr_d[y_tr == 0])) + float(np.median(s_tr_d[y_tr == 1])))
    uniq = np.sort(np.unique(s_tr_d))
    cands = [mid_med]
    if len(uniq) > 1:
        cands.extend((0.5 * (uniq[:-1] + uniq[1:])).tolist())
    best_thr = mid_med
    best_key = (-1.0, -1e9)
    for thr in cands:
        pred_tr = (s_tr_d >= thr).astype(int)
        f1_tr = float(f1_score(y_tr, pred_tr, average="macro", zero_division=0))
        key = (round(f1_tr, 6), -abs(thr - mid_med))
        if key > best_key:
            best_key = key
            best_thr = float(thr)

    preds = (s_te_d >= best_thr).astype(int)
    # Smooth monotonic score for ROC-AUC
    std_tr = float(np.std(s_tr_d)) + 1e-8
    probs = 1.0 / (1.0 + np.exp(-np.clip((s_te_d - best_thr) / std_tr, -20, 20)))
    return compute_clf_metrics(y_te, preds, probs, 2)


# =============================================================================
# Metric Computation (Zero Silent AUC=0.5) & Statistical Testing
# =============================================================================
def compute_clf_metrics(y_true, y_pred, probs, n_classes: int):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    acc = float(accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    kap = float(cohen_kappa_score(y_true, y_pred))
    if len(np.unique(y_true)) < n_classes:
        raise ValueError(f"Expected {n_classes} classes in y_true, got {np.unique(y_true)}")
    if n_classes == 2:
        auc = float(roc_auc_score(y_true, probs))
    else:
        auc = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
    return {
        "acc": acc, "f1": f1, "precision": prec, "recall": rec, "kappa": kap, "auc": auc,
        "y_true": y_true.tolist(), "y_pred": y_pred.tolist(),
    }


def agg_metrics(metrics_list: List[Dict]) -> Dict[str, float]:
    out = {}
    for k in ["acc", "f1", "precision", "recall", "kappa", "auc"]:
        vals = [m[k] for m in metrics_list]
        out[f"{k}_mean"] = float(np.mean(vals))
        out[f"{k}_std"] = float(np.std(vals))
    # Also compute pooled OOF sample-level accuracy & macro-F1 across all folds!
    yt_all = np.concatenate([m["y_true"] for m in metrics_list])
    yp_all = np.concatenate([m["y_pred"] for m in metrics_list])
    out["pooled_n"] = int(len(yt_all))
    out["pooled_correct"] = int((yt_all == yp_all).sum())
    out["pooled_acc"] = float(accuracy_score(yt_all, yp_all))
    out["pooled_f1"] = float(f1_score(yt_all, yp_all, average="macro", zero_division=0))
    return out


def paired_comparison_stats(ref_list: List[Dict], base_list: List[Dict]) -> Dict:
    """
    Computes exact paired Wilcoxon signed-rank test on fold-level Macro-F1,
    exact Win/Tie/Loss split counts, mean F1 gain, and exact two-sided McNemar test
    on pooled sample-level paired predictions.
    """
    f_ref = np.array([m["f1"] for m in ref_list], dtype=float)
    f_base = np.array([m["f1"] for m in base_list], dtype=float)
    diff = f_ref - f_base
    wins = int((diff > 1e-9).sum())
    ties = int((np.abs(diff) <= 1e-9).sum())
    losses = int((diff < -1e-9).sum())
    if np.all(np.abs(diff) <= 1e-9):
        w_stat, w_p = 0.0, 1.0
    else:
        res = wilcoxon(f_ref, f_base, zero_method="wilcox", alternative="two-sided")
        w_stat, w_p = float(res.statistic), float(res.pvalue)

    # Pooled paired sample-level exact McNemar test (note: 3 repeats share samples; reported alongside fold stats)
    yt = np.concatenate([m["y_true"] for m in ref_list])
    c_ref = (np.concatenate([m["y_pred"] for m in ref_list]) == yt)
    c_base = (np.concatenate([m["y_pred"] for m in base_list]) == yt)
    b_only_ref = int((c_ref & (~c_base)).sum())
    c_only_base = int(((~c_ref) & c_base).sum())
    n_disc = b_only_ref + c_only_base
    mcnemar_p = float(binomtest(min(b_only_ref, c_only_base), n_disc, 0.5, alternative="two-sided").pvalue) if n_disc > 0 else 1.0

    return {
        "mean_f1_diff": float(np.mean(diff)),
        "wins": wins, "ties": ties, "losses": losses,
        "wilcoxon_stat": w_stat, "wilcoxon_p": w_p,
        "mcnemar_ref_only": b_only_ref, "mcnemar_base_only": c_only_base,
        "mcnemar_exact_p": mcnemar_p,
    }


# =============================================================================
# Model Training Helpers
# =============================================================================
def fit_graph_or_set_model(
    train_graphs,
    n_classes: int,
    seed: int = 42,
    epochs: int = 60,
    hidden_dim: int = 64,
    lr: float = 2.0e-3,
    is_regression: bool = False,
    node_only: bool = False,
):
    set_global_seed(seed)
    in_dim = train_graphs[0].x.size(1)
    edge_dim = train_graphs[0].edge_attr.size(1)
    out_dim = 1 if is_regression else n_classes
    if node_only:
        model = NodeOnlyPeakSetNet(
            in_dim=in_dim, edge_dim=edge_dim, hidden_dim=hidden_dim,
            out_dim=out_dim, dropout=0.20, alpha_res=0.15
        ).to(DEVICE)
    else:
        model = SCPeakChainGINE(
            in_dim=in_dim, edge_dim=edge_dim, hidden_dim=hidden_dim,
            out_dim=out_dim, dropout=0.20, edge_drop_prob=0.05, alpha_res=0.15
        ).to(DEVICE)
    loader = PyGLoader(train_graphs, batch_size=24, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.SmoothL1Loss(beta=0.05) if is_regression else nn.CrossEntropyLoss()

    model.train()
    for _ in range(epochs):
        for batch in loader:
            batch = batch.to(DEVICE)
            opt.zero_grad()
            out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
            if is_regression:
                pred = torch.sigmoid(out.squeeze(-1))
                loss = crit(pred, batch.y.view(-1).float())
            else:
                loss = crit(out, batch.y.view(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
    model.eval()
    return model


def eval_gnn_clf(model, test_graphs, n_classes: int):
    model.eval()
    loader = PyGLoader(test_graphs, batch_size=16, shuffle=False)
    preds, trues, probs_list = [], [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(DEVICE)
            logits = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
            p = torch.softmax(logits, dim=-1).cpu().numpy()
            probs_list.append(p)
            preds.extend(np.argmax(p, axis=1).tolist())
            trues.extend(batch.y.view(-1).cpu().tolist())
    probs_all = np.concatenate(probs_list, axis=0)
    probs = probs_all[:, 1] if n_classes == 2 else probs_all
    return compute_clf_metrics(np.array(trues), np.array(preds), probs, n_classes)


def eval_gnn_reg(model, test_graphs):
    model.eval()
    loader = PyGLoader(test_graphs, batch_size=16, shuffle=False)
    preds, trues = [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(DEVICE)
            out = torch.sigmoid(model(batch.x, batch.edge_index, batch.edge_attr, batch.batch).squeeze(-1))
            preds.extend(out.cpu().numpy().tolist())
            trues.extend(batch.y.view(-1).cpu().numpy().tolist())
    y_t, y_p = np.array(trues), np.array(preds)
    return {
        "r2": float(r2_score(y_t, y_p)),
        "rmsep": float(np.sqrt(mean_squared_error(y_t, y_p))),
        "mae": float(mean_absolute_error(y_t, y_p)),
        "y_true": y_t.tolist(),
        "y_pred": y_p.tolist(),
    }


def fit_torch_baseline(mtype: str, Xtr_in: np.ndarray, ytr: np.ndarray, seed: int, n_classes: int = 2, epochs: int = 55, augment: bool = True, is_reg: bool = False):
    set_global_seed(seed)
    if augment and not is_reg:
        Xa, ya = in_fold_train_mixup_only(Xtr_in, ytr, target_per_class=36 if n_classes == 2 else 45, seed=seed)
    else:
        Xa, ya = Xtr_in, ytr
    if mtype == "1dcnn":
        xt = torch.tensor(np.transpose(Xa[:, ::8, :], (0, 2, 1)), dtype=torch.float32)
        m = Baseline1DCNN(in_ch=Xa.shape[2], out_dim=1 if is_reg else n_classes).to(DEVICE)
        sc_n = None
    elif mtype == "2dcnn":
        xt = torch.tensor(Xa[:, None, ::8, :], dtype=torch.float32)
        m = Baseline2DCNN(out_dim=1 if is_reg else n_classes).to(DEVICE)
        sc_n = None
    else:
        sc_n = StandardScaler()
        xt = torch.tensor(sc_n.fit_transform(to_binned_flat(Xa, n_bins=120)), dtype=torch.float32)
        m = BaselineMLP(in_dim=xt.shape[1], out_dim=1 if is_reg else n_classes).to(DEVICE)

    yt = torch.tensor(ya, dtype=torch.float32 if is_reg else torch.long)
    dl = TorchLoader(TensorDataset(xt, yt), batch_size=24, shuffle=True)
    opt = torch.optim.AdamW(m.parameters(), lr=2.0e-3, weight_decay=2e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.SmoothL1Loss(beta=0.05) if is_reg else nn.CrossEntropyLoss()
    m.train()
    for _ in range(epochs):
        for bx, by in dl:
            opt.zero_grad()
            out = m(bx)
            loss = crit(torch.sigmoid(out.squeeze(-1)), by) if is_reg else crit(out, by)
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 2.0)
            opt.step()
        sch.step()
    m.eval()
    return m, sc_n


def build_shared_perturbed_channels(X_raw_trim_te: np.ndarray, t_trim: np.ndarray, ref_scales_all: np.ndarray, ch_indices: np.ndarray, ptype: str, severity: str, seed: int) -> np.ndarray:
    """
    Perturbs ONLY the required union of channels jointly so that EVERY model evaluated on
    (split_i, ptype, severity) experiences the EXACT SAME nonlinear RT warp, global intensity
    factor, baseline drift, and noise realizations on its respective channels!
    """
    sub_raw = X_raw_trim_te[:, :, ch_indices]
    sub_ref = ref_scales_all[ch_indices]
    pert_raw = apply_realistic_perturbation(sub_raw, t_trim, ptype, severity=severity, seed=seed, ref_channel_scales=sub_ref)
    return online_preprocess_keywaves(pert_raw)


# =============================================================================
# STUDY 1: Unified Primary Licorice Benchmark + 5-Type Matrix + P1 Controls + OOF Explainability
# =============================================================================
def run_unified_licorice_study1(X_raw, y, time_raw, wave_axis, names):
    t_mask = (time_raw >= CANONICAL_PREPROC["t_min"]) & (time_raw <= CANONICAL_PREPROC["t_max"])
    t_trim = time_raw[t_mask]
    X_asls_all = np.load(CACHE_DIR / "licorice_real_30_asls.npz", allow_pickle=True)["X_proc"]
    X_raw_trim = X_raw[:, t_mask, :]

    df_peaks = pd.read_csv(RESULTS_DIR / "peaks_uv_characterization_licorice.csv")
    peak_defs_24 = [(float(r["RT_min"]), float(r["Quant_Wave_nm"])) for _, r in df_peaks.iterrows()]
    # P02 = idx 1 (1.680 min, 283.1 nm), P23 = idx 22 (15.549 min, 250.6 nm)
    idx_p02 = int(df_peaks.index[df_peaks["Peak_ID"] == "P02"][0])
    idx_p23 = int(df_peaks.index[df_peaks["Peak_ID"] == "P23"][0])
    peak_wave_indices = sorted({int(np.argmin(np.abs(wave_axis - qw))) for _, qw in peak_defs_24})

    single_ref_idx = int(np.argmin(np.abs(wave_axis - 254.0)))
    svd_grid_w = np.linspace(10, 260, 25, dtype=int)

    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)

    all_models = [
        "Single-Peak P02 (283.1 nm)",
        "Peak-Ratio P02/P23",
        "24-Peak Area + LR",
        "PLS-DA (Single 254nm)",
        "PLS-DA (CD-KWS 5-Wave)",
        "SVD-3D + PLS-DA",
        "SVM-RBF (CD-KWS)",
        "Random Forest (CD-KWS)",
        "MLP (CD-KWS)",
        "1D-CNN (Raw CD-KWS)",
        "1D-CNN (RT-Aligned)",
        "2D-CNN (DAD Map)",
        "Node-Only Peak-Set (0 MP)",
        "SC-PeakChain-GNN (Ours)",
    ]
    ptypes = ["rt_nonlinear", "intensity", "noise", "baseline", "combined"]
    sevs = ["low", "medium", "high"]

    # Main benchmark regimes (4 primary regimes)
    main_regimes = ["clean", "dilution_40pct", "combined_medium", "combined_high"]
    store_main = {reg: {m: [] for m in all_models} for reg in main_regimes}

    # 5-type x 3-severity matrix (all 14 models on the exact same 15 splits!)
    store_matrix = {pt: {sv: {m: [] for m in all_models} for sv in sevs} for pt in ptypes}

    # OOF Explainability + Structural Graph Audit (Repeat 1 = splits 0..4 = 30 unique held-out samples)
    oof_node_rows = []
    oof_edge_rows = []
    fidelity_fold_curves = []
    graph_audit_per_sample = []

    for split_i, (tr, te) in enumerate(rskf.split(np.zeros(len(y)), y)):
        kw_idx, _, _ = select_chromophore_diverse_wavelengths(X_asls_all[tr], y[tr], wave_axis, top_k=5, min_wave_gap=15.0)
        kw_nm = wave_axis[kw_idx]
        ref_scales_all = np.percentile(X_asls_all[tr], 99.5, axis=(0, 1)) + 1e-6

        Xtr_kw = X_asls_all[tr][:, :, kw_idx]
        Xte_kw_clean = X_asls_all[te][:, :, kw_idx]
        Xtr_bal, _, ch_sc = balance_channels(Xtr_kw, Xte_kw_clean)

        # Union of ALL wavelength indices needed for this split (CD-KWS 5w + 24 peak quant waves + 254nm + SVD 25w)
        # Perturbing this union jointly guarantees EVERY model receives the EXACT SAME sample-level RT warp & intensity shift!
        union_w = np.array(sorted(set(kw_idx.tolist()) | set(peak_wave_indices) | {single_ref_idx} | set(svd_grid_w.tolist())), dtype=int)
        w_to_pos = {int(w): pos for pos, w in enumerate(union_w)}
        pos_kw = np.array([w_to_pos[int(w)] for w in kw_idx], dtype=int)
        pos_s1 = np.array([w_to_pos[single_ref_idx]], dtype=int)
        pos_svd = np.array([w_to_pos[int(w)] for w in svd_grid_w], dtype=int)
        # Peak definitions mapped onto union_w wave axis
        union_waves_nm = wave_axis[union_w]

        # ---- Fit ALL models ONCE on clean training fold ----
        # 1) Simple-peak & 24-peak controls
        A_tr_24 = integrate_fixed_peak_table(X_asls_all[tr], t_trim, wave_axis, peak_defs_24)
        sc_24 = StandardScaler()
        A_tr_24_s = sc_24.fit_transform(A_tr_24)
        lr_24 = LogisticRegression(C=1.0, max_iter=1000, random_state=42).fit(A_tr_24_s, y[tr])
        p02_tr = np.log10(A_tr_24[:, idx_p02] + 1e-6)
        rat_tr = np.log10((A_tr_24[:, idx_p02] + 1e-6) / (A_tr_24[:, idx_p23] + 1e-6))

        # 2) Single-wave PLS-DA (254 nm)
        s1_tr = to_binned_flat(X_asls_all[tr][:, :, [single_ref_idx]], n_bins=120)
        sc_s1 = StandardScaler()
        pls_s1 = PLSRegression(n_components=4).fit(sc_s1.fit_transform(s1_tr), y[tr].astype(float))

        # 3) Key-wave PLS-DA, SVM-RBF, Random Forest
        Ftr_kw = to_binned_flat(Xtr_bal, n_bins=120)
        sc_kw = StandardScaler()
        Ftr_kw_s = sc_kw.fit_transform(Ftr_kw)
        pls_kw = PLSRegression(n_components=4).fit(Ftr_kw_s, y[tr].astype(float))
        svm_kw = SVC(C=3.0, kernel="rbf", gamma="scale", probability=True, random_state=42).fit(Ftr_kw_s, y[tr])
        rf_kw = RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42, n_jobs=1).fit(Ftr_kw_s, y[tr])

        # 4) SVD-3D + PLS-DA
        Ftr_svd = to_binned_flat(X_asls_all[tr][:, :, svd_grid_w], n_bins=60)
        sc_svd = StandardScaler()
        pca_svd = PCA(n_components=min(12, len(tr) - 1), random_state=42)
        Ztr_svd = pca_svd.fit_transform(sc_svd.fit_transform(Ftr_svd))
        pls_svd = PLSRegression(n_components=4).fit(Ztr_svd, y[tr].astype(float))

        # 5) Neural Baselines (MLP, 1D-CNN, 1D-CNN Aligned, 2D-CNN)
        seed_s = 42 + split_i
        cnn1d_m, _ = fit_torch_baseline("1dcnn", Xtr_bal, y[tr], seed=seed_s, n_classes=2, epochs=55)
        Xtr_al, _ = align_chromatograms_xcorr(Xtr_bal, Xtr_bal)
        cnn1da_m, _ = fit_torch_baseline("1dcnn", Xtr_al, y[tr], seed=seed_s, n_classes=2, epochs=55)
        cnn2d_m, _ = fit_torch_baseline("2dcnn", Xtr_bal, y[tr], seed=seed_s, n_classes=2, epochs=55)
        mlp_m, mlp_sc = fit_torch_baseline("mlp", Xtr_bal, y[tr], seed=seed_s, n_classes=2, epochs=55)

        # 6) Peak-Graph / Peak-Set Models (Node-Only 0 MP & Full SC-PeakChain-GNN)
        Xtr_aug, ytr_aug = in_fold_train_mixup_only(Xtr_kw, y[tr], target_per_class=36, seed=seed_s)
        train_graphs = [
            build_sc_peakchain_graph(Xtr_aug[i], t_trim, kw_nm, int(ytr_aug[i]), f"tr_{i}", ch_sc)
            for i in range(len(ytr_aug))
        ]
        nodeonly_m = fit_graph_or_set_model(train_graphs, n_classes=2, seed=seed_s, epochs=60, node_only=True)
        gnn_m = fit_graph_or_set_model(train_graphs, n_classes=2, seed=seed_s, epochs=60, node_only=False)

        # Unified evaluation function on a union-channel test tensor [N_te, T, len(union_w)]
        def _eval_all_on_union(Xte_union: np.ndarray, dest_dict: Dict[str, List]):
            Xte_kw = Xte_union[:, :, pos_kw]
            Xte_s1 = Xte_union[:, :, pos_s1]
            Xte_svd = Xte_union[:, :, pos_svd]
            Xte_bal = (Xte_kw / ch_sc[None, None, :]).astype(np.float32)

            # Simple-peak controls
            A_te_24 = integrate_fixed_peak_table(Xte_union, t_trim, union_waves_nm, peak_defs_24)
            p02_te = np.log10(A_te_24[:, idx_p02] + 1e-6)
            rat_te = np.log10((A_te_24[:, idx_p02] + 1e-6) / (A_te_24[:, idx_p23] + 1e-6))
            dest_dict["Single-Peak P02 (283.1 nm)"].append(fit_eval_1d_threshold(p02_tr, y[tr], p02_te, y[te]))
            dest_dict["Peak-Ratio P02/P23"].append(fit_eval_1d_threshold(rat_tr, y[tr], rat_te, y[te]))
            A_te_24_s = sc_24.transform(A_te_24)
            dest_dict["24-Peak Area + LR"].append(
                compute_clf_metrics(y[te], lr_24.predict(A_te_24_s), lr_24.predict_proba(A_te_24_s)[:, 1], 2)
            )

            # Single-wave PLS-DA
            sc_p1 = pls_s1.predict(sc_s1.transform(to_binned_flat(Xte_s1, n_bins=120))).ravel()
            dest_dict["PLS-DA (Single 254nm)"].append(compute_clf_metrics(y[te], (sc_p1 >= 0.5).astype(int), np.clip(sc_p1, 0, 1), 2))

            # CD-KWS Tabular
            Fte_kw = to_binned_flat(Xte_bal, n_bins=120)
            Fte_kw_s = sc_kw.transform(Fte_kw)
            sc_pk = pls_kw.predict(Fte_kw_s).ravel()
            dest_dict["PLS-DA (CD-KWS 5-Wave)"].append(compute_clf_metrics(y[te], (sc_pk >= 0.5).astype(int), np.clip(sc_pk, 0, 1), 2))
            dest_dict["SVM-RBF (CD-KWS)"].append(compute_clf_metrics(y[te], svm_kw.predict(Fte_kw_s), svm_kw.predict_proba(Fte_kw_s)[:, 1], 2))
            dest_dict["Random Forest (CD-KWS)"].append(compute_clf_metrics(y[te], rf_kw.predict(Fte_kw_s), rf_kw.predict_proba(Fte_kw_s)[:, 1], 2))

            # SVD-3D + PLS-DA (NO double-StandardScaler)
            Zte_svd = pca_svd.transform(sc_svd.transform(to_binned_flat(Xte_svd, n_bins=60)))
            sc_ps = pls_svd.predict(Zte_svd).ravel()
            dest_dict["SVD-3D + PLS-DA"].append(compute_clf_metrics(y[te], (sc_ps >= 0.5).astype(int), np.clip(sc_ps, 0, 1), 2))

            # Neural baselines
            with torch.no_grad():
                pm = torch.softmax(mlp_m(torch.tensor(mlp_sc.transform(Fte_kw), dtype=torch.float32)), dim=-1).numpy()
                dest_dict["MLP (CD-KWS)"].append(compute_clf_metrics(y[te], np.argmax(pm, 1), pm[:, 1], 2))
                p1 = torch.softmax(cnn1d_m(torch.tensor(np.transpose(Xte_bal[:, ::8, :], (0, 2, 1)), dtype=torch.float32)), dim=-1).numpy()
                dest_dict["1D-CNN (Raw CD-KWS)"].append(compute_clf_metrics(y[te], np.argmax(p1, 1), p1[:, 1], 2))
                _, Xte_al = align_chromatograms_xcorr(Xtr_bal, Xte_bal)
                p1a = torch.softmax(cnn1da_m(torch.tensor(np.transpose(Xte_al[:, ::8, :], (0, 2, 1)), dtype=torch.float32)), dim=-1).numpy()
                dest_dict["1D-CNN (RT-Aligned)"].append(compute_clf_metrics(y[te], np.argmax(p1a, 1), p1a[:, 1], 2))
                p2 = torch.softmax(cnn2d_m(torch.tensor(Xte_bal[:, None, ::8, :], dtype=torch.float32)), dim=-1).numpy()
                dest_dict["2D-CNN (DAD Map)"].append(compute_clf_metrics(y[te], np.argmax(p2, 1), p2[:, 1], 2))

            # Graph / Set models
            te_graphs = [
                build_sc_peakchain_graph(Xte_kw[i], t_trim, kw_nm, int(y[te][i]), str(names[te[i]]), ch_sc)
                for i in range(len(te))
            ]
            dest_dict["Node-Only Peak-Set (0 MP)"].append(eval_gnn_clf(nodeonly_m, te_graphs, 2))
            dest_dict["SC-PeakChain-GNN (Ours)"].append(eval_gnn_clf(gnn_m, te_graphs, 2))
            return te_graphs

        # Eval 1: Clean
        te_clean_graphs = _eval_all_on_union(X_asls_all[te][:, :, union_w], store_main["clean"])

        # Eval 2: Dilution ±40%
        rng_d = np.random.default_rng(5000 + split_i)
        d_scales = rng_d.uniform(0.60, 1.40, size=(len(te), 1, 1)).astype(np.float32)
        Xte_union_dil = online_preprocess_keywaves(X_raw_trim[te][:, :, union_w] * d_scales)
        _eval_all_on_union(Xte_union_dil, store_main["dilution_40pct"])

        # Eval 3: Full 5-Type x 3-Severity Perturbation Matrix!
        # Deterministic seed scheme shared with Study 2 & Study 3 (Ablation):
        #   combined medium -> seed = 7000 + split_i
        #   combined high   -> seed = 8000 + split_i
        #   other types     -> seed = 9000 + pt_idx*200 + sv_idx*50 + split_i
        for pt_idx, pt in enumerate(ptypes):
            for sv_idx, sv in enumerate(sevs):
                if pt == "combined" and sv == "medium":
                    p_seed = 7000 + split_i
                elif pt == "combined" and sv == "high":
                    p_seed = 8000 + split_i
                else:
                    p_seed = 9000 + pt_idx * 200 + sv_idx * 50 + split_i
                Xte_union_p = build_shared_perturbed_channels(
                    X_raw_trim[te], t_trim, ref_scales_all, union_w, pt, sv, p_seed
                )
                _eval_all_on_union(Xte_union_p, store_matrix[pt][sv])
                # Mirror combined_medium & combined_high directly into store_main (100% identical!)
                if pt == "combined" and sv == "medium":
                    for m in all_models:
                        store_main["combined_medium"][m].append(store_matrix[pt][sv][m][-1])
                elif pt == "combined" and sv == "high":
                    for m in all_models:
                        store_main["combined_high"][m].append(store_matrix[pt][sv][m][-1])

        # Repeat 1 (splits 0..4): OOF Signed IG + Attention + Feature-Masking (10 rand trials) + Graph Audit!
        if split_i < 5:
            node_abs_scores = []
            for g_one in te_clean_graphs:
                exp = signed_integrated_gradients_graph(gnn_m, g_one, target_class=1, steps=32, device=DEVICE)
                node_abs_scores.append(exp["node_abs_ig"])
                rt_arr = g_one.node_rt_min.numpy()
                wv_arr = g_one.node_wave_nm.numpy()
                nh_arr = g_one.node_net_height.numpy()
                na_arr = g_one.node_net_area.numpy()
                att_arr = exp["attention"]

                # Exact structural audit for this sample
                p01_mask = (np.abs(rt_arr - 1.355) <= 0.15) & (wv_arr >= 275.0) & (wv_arr <= 315.0)
                p02_mask = (np.abs(rt_arr - 1.680) <= 0.15) & (wv_arr >= 275.0) & (wv_arr <= 315.0)
                p23_mask = (np.abs(rt_arr - 15.549) <= 0.20) & (wv_arr >= 235.0) & (wv_arr <= 260.0)
                src = g_one.edge_index[0].numpy()
                dst = g_one.edge_index[1].numpy()
                et = g_one.edge_type.numpy()

                has_direct_p02_p23_t2 = False
                p02_ids = set(np.where(p02_mask)[0].tolist())
                p23_ids = set(np.where(p23_mask)[0].tolist())
                for s_i, d_i, t_i in zip(src, dst, et):
                    if t_i == 2 and ((s_i in p02_ids and d_i in p23_ids) or (d_i in p02_ids and s_i in p23_ids)):
                        has_direct_p02_p23_t2 = True
                        break

                graph_audit_per_sample.append({
                    "fold": split_i + 1,
                    "sample_name": g_one.sample_name,
                    "true_label": int(g_one.y.item()),
                    "pred_label": int(exp["pred_class"]),
                    "prob_zgc": float(exp["probs"][1]),
                    "num_nodes": int(g_one.num_nodes),
                    "num_edges": int(len(src)),
                    "n_p01_nodes": int(p01_mask.sum()),
                    "n_p02_nodes": int(p02_mask.sum()),
                    "n_p23_nodes": int(p23_mask.sum()),
                    "p01_att_sum": float(att_arr[p01_mask].sum()),
                    "p02_att_sum": float(att_arr[p02_mask].sum()),
                    "p01_p02_att_sum": float(att_arr[p01_mask | p02_mask].sum()),
                    "has_direct_p02_p23_type2_edge": bool(has_direct_p02_p23_t2),
                })

                for nid in range(g_one.num_nodes):
                    oof_node_rows.append({
                        "fold": split_i + 1,
                        "sample_name": g_one.sample_name,
                        "true_label": int(g_one.y.item()),
                        "pred_label": int(exp["pred_class"]),
                        "prob_zgc": float(exp["probs"][1]),
                        "rt_min": float(rt_arr[nid]),
                        "wave_nm": float(wv_arr[nid]),
                        "net_height": float(nh_arr[nid]),
                        "net_area": float(na_arr[nid]),
                        "attention": float(att_arr[nid]),
                        "signed_ig_zgc": float(exp["node_signed_ig"][nid]),
                        "abs_ig": float(exp["node_abs_ig"][nid]),
                    })

                et_names = {0: "Elution_Chain", 1: "Coeluting_Spectral", 2: "Anchor_Ratio"}
                for eid in range(len(src)):
                    oof_edge_rows.append({
                        "fold": split_i + 1,
                        "sample_name": g_one.sample_name,
                        "true_label": int(g_one.y.item()),
                        "edge_type": et_names[int(et[eid])],
                        "src_rt": float(rt_arr[src[eid]]),
                        "dst_rt": float(rt_arr[dst[eid]]),
                        "src_wave": float(wv_arr[src[eid]]),
                        "dst_wave": float(wv_arr[dst[eid]]),
                        "signed_ig_zgc": float(exp["edge_signed_ig"][eid]),
                        "abs_ig": float(exp["edge_abs_ig"][eid]),
                    })

            fid = evaluate_fidelity_curves(gnn_m, te_clean_graphs, node_abs_scores, n_rand_trials=10, device=DEVICE)
            fidelity_fold_curves.append(fid)

        if (split_i + 1) % 3 == 0 or (split_i + 1) == 15:
            print(f"  [Study 1 Unified Licorice] completed {split_i+1}/15 splits", flush=True)

    # Aggregate main regimes + paired statistical tests on BOTH combined_medium and combined_high
    summary_main = {reg: {m: agg_metrics(store_main[reg][m]) for m in all_models} for reg in main_regimes}
    per_fold_f1 = {reg: {m: [x["f1"] for x in store_main[reg][m]] for m in all_models} for reg in main_regimes}
    paired_stats = {}
    for reg in ["dilution_40pct", "combined_medium", "combined_high"]:
        paired_stats[reg] = {}
        ref_l = store_main[reg]["SC-PeakChain-GNN (Ours)"]
        for m in all_models:
            if m == "SC-PeakChain-GNN (Ours)":
                continue
            paired_stats[reg][m] = paired_comparison_stats(ref_l, store_main[reg][m])

    # Aggregate 5-type x 3-severity matrix
    summary_matrix = {
        "clean": {m: agg_metrics(store_main["clean"][m]) for m in all_models},
        "perturbations": {
            pt: {sv: {m: agg_metrics(store_matrix[pt][sv][m]) for m in all_models} for sv in sevs}
            for pt in ptypes
        },
    }

    # Aggregate Fidelity+ curves
    n_k = len(fidelity_fold_curves[0])
    fid_agg = []
    for ki in range(n_k):
        fid_agg.append({
            "mask_fraction": fidelity_fold_curves[0][ki]["mask_fraction"],
            "n_rand_trials": 10,
            "top_masked_prob_mean": float(np.mean([c[ki]["top_masked_prob_mean"] for c in fidelity_fold_curves])),
            "top_masked_prob_std": float(np.std([c[ki]["top_masked_prob_mean"] for c in fidelity_fold_curves])),
            "top_masked_acc_mean": float(np.mean([c[ki]["top_masked_acc_mean"] for c in fidelity_fold_curves])),
            "rand_masked_prob_mean": float(np.mean([c[ki]["rand_masked_prob_mean"] for c in fidelity_fold_curves])),
            "rand_masked_prob_std": float(np.std([c[ki]["rand_masked_prob_mean"] for c in fidelity_fold_curves])),
            "rand_masked_acc_mean": float(np.mean([c[ki]["rand_masked_acc_mean"] for c in fidelity_fold_curves])),
        })

    # Save OOF CSVs & Audit Summary
    pd.DataFrame(oof_node_rows).to_csv(RESULTS_DIR / "oof_node_signed_ig_licorice.csv", index=False)
    pd.DataFrame(oof_edge_rows).to_csv(RESULTS_DIR / "oof_edge_signed_ig_licorice.csv", index=False)
    df_audit = pd.DataFrame(graph_audit_per_sample)
    df_audit.to_csv(RESULTS_DIR / "oof_graph_audit_licorice.csv", index=False)

    zgc_aud = df_audit[df_audit["true_label"] == 1]
    gc_aud = df_audit[df_audit["true_label"] == 0]
    audit_summary = {
        "n_zgc_with_p01": int((zgc_aud["n_p01_nodes"] > 0).sum()),
        "n_zgc_with_p02": int((zgc_aud["n_p02_nodes"] > 0).sum()),
        "n_gc_with_p01": int((gc_aud["n_p01_nodes"] > 0).sum()),
        "n_gc_with_p02": int((gc_aud["n_p02_nodes"] > 0).sum()),
        "n_zgc_with_direct_p02_p23_type2_edge": int(zgc_aud["has_direct_p02_p23_type2_edge"].sum()),
        "zgc_p01_p02_att_mean": float(zgc_aud["p01_p02_att_sum"].mean()),
        "zgc_p01_p02_att_sd": float(zgc_aud["p01_p02_att_sum"].std(ddof=1)),
        "zgc_p01_p02_att_min": float(zgc_aud["p01_p02_att_sum"].min()),
        "zgc_p01_p02_att_max": float(zgc_aud["p01_p02_att_sum"].max()),
        "zgc_p01_p02_att_values": zgc_aud["p01_p02_att_sum"].tolist(),
        "zgc_sample_names": zgc_aud["sample_name"].tolist(),
        "mean_nodes_per_graph": float(df_audit["num_nodes"].mean()),
        "mean_edges_per_graph": float(df_audit["num_edges"].mean()),
    }
    print(f"  [Graph Structural Audit] ZGC P01={audit_summary['n_zgc_with_p01']}/15, P02={audit_summary['n_zgc_with_p02']}/15, "
          f"P02-P23 Type2 edge={audit_summary['n_zgc_with_direct_p02_p23_type2_edge']}/15, "
          f"P01+P02 att={audit_summary['zgc_p01_p02_att_mean']*100:.1f}% (range {audit_summary['zgc_p01_p02_att_min']*100:.1f}%-{audit_summary['zgc_p01_p02_att_max']*100:.1f}%)", flush=True)

    return {
        "study1_real_licorice": summary_main,
        "study1_per_fold_f1": per_fold_f1,
        "study1_paired_stats": paired_stats,
        "study2_5type_perturbation": summary_matrix,
        "fidelity_curves": fid_agg,
        "oof_graph_audit": audit_summary,
    }


# =============================================================================
# STUDY 2 (P1 CONTROL): Marker-Ablated Challenge (RT >= 2.00 min, w/o P01 & P02)
# =============================================================================
def run_marker_ablated_challenge(X_raw, y, time_raw, wave_axis, names):
    """
    Removes the early polar window [1.15, 2.00) min completely (eliminating P01 at 1.355 min
    and P02 at 1.680 min), retaining ONLY endogenous licorice constituents (RT 2.00-18.50 min, P03-P24).
    Tests whether SC-PeakChain-GNN, Node-Only Peak-Set, 22-Peak LR, PLS-DA, SVM-RBF, and
    1D-CNN (RT-Aligned) can still distinguish Raw GC vs Honey-Roasted ZGC across Clean,
    Dilution ±40%, Medium Combined Drift, and High Combined Drift on the exact same 15 splits!
    """
    t_mask_full = (time_raw >= CANONICAL_PREPROC["t_min"]) & (time_raw <= CANONICAL_PREPROC["t_max"])
    t_trim_full = time_raw[t_mask_full]
    cut_mask = t_trim_full >= 2.00
    t_cut = t_trim_full[cut_mask]

    X_asls_full = np.load(CACHE_DIR / "licorice_real_30_asls.npz", allow_pickle=True)["X_proc"]
    X_asls_cut = X_asls_full[:, cut_mask, :]
    X_raw_trim_full = X_raw[:, t_mask_full, :]

    df_peaks = pd.read_csv(RESULTS_DIR / "peaks_uv_characterization_licorice.csv")
    df_p22 = df_peaks[~df_peaks["Peak_ID"].isin(["P01", "P02"])].reset_index(drop=True)
    peak_defs_22 = [(float(r["RT_min"]), float(r["Quant_Wave_nm"])) for _, r in df_p22.iterrows()]
    peak_w_idx_22 = sorted({int(np.argmin(np.abs(wave_axis - qw))) for _, qw in peak_defs_22})

    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)
    models = [
        "22-Peak Area + LR (w/o P01-P02)",
        "PLS-DA (w/o P01-P02)",
        "SVM-RBF (w/o P01-P02)",
        "1D-CNN Aligned (w/o P01-P02)",
        "Node-Only Peak-Set (w/o P01-P02)",
        "SC-PeakChain-GNN (w/o P01-P02)",
    ]
    regimes = ["clean", "dilution_40pct", "combined_medium", "combined_high"]
    store = {reg: {m: [] for m in models} for reg in regimes}

    for split_i, (tr, te) in enumerate(rskf.split(np.zeros(len(y)), y)):
        # Select 5 CD-KWS wavelengths strictly on the RT >= 2.00 min endogenous window!
        kw_idx, _, _ = select_chromophore_diverse_wavelengths(X_asls_cut[tr], y[tr], wave_axis, top_k=5, min_wave_gap=15.0)
        kw_nm = wave_axis[kw_idx]
        ref_scales_all = np.percentile(X_asls_full[tr], 99.5, axis=(0, 1)) + 1e-6

        union_w = np.array(sorted(set(kw_idx.tolist()) | set(peak_w_idx_22)), dtype=int)
        w_to_pos = {int(w): pos for pos, w in enumerate(union_w)}
        pos_kw = np.array([w_to_pos[int(w)] for w in kw_idx], dtype=int)
        union_waves_nm = wave_axis[union_w]

        Xtr_kw = X_asls_cut[tr][:, :, kw_idx]
        Xtr_bal, _, ch_sc = balance_channels(Xtr_kw, Xtr_kw)

        # Fit 22-peak LR
        A_tr = integrate_fixed_peak_table(X_asls_cut[tr], t_cut, wave_axis, peak_defs_22)
        sc_22 = StandardScaler()
        lr_22 = LogisticRegression(C=1.0, max_iter=1000, random_state=42).fit(sc_22.fit_transform(A_tr), y[tr])

        # Fit PLS-DA, SVM-RBF
        Ftr = to_binned_flat(Xtr_bal, n_bins=120)
        sc_tab = StandardScaler()
        Ftr_s = sc_tab.fit_transform(Ftr)
        pls = PLSRegression(n_components=4).fit(Ftr_s, y[tr].astype(float))
        svm = SVC(C=3.0, kernel="rbf", gamma="scale", probability=True, random_state=42).fit(Ftr_s, y[tr])

        # Fit 1D-CNN Aligned
        seed_s = 42 + split_i
        Xtr_al, _ = align_chromatograms_xcorr(Xtr_bal, Xtr_bal)
        c1a_m, _ = fit_torch_baseline("1dcnn", Xtr_al, y[tr], seed=seed_s, n_classes=2, epochs=55)

        # Fit Node-Only & SC-PeakChain-GNN
        Xtr_aug, ytr_aug = in_fold_train_mixup_only(Xtr_kw, y[tr], target_per_class=36, seed=seed_s)
        tr_g = [build_sc_peakchain_graph(Xtr_aug[i], t_cut, kw_nm, int(ytr_aug[i]), f"tr_{i}", ch_sc) for i in range(len(ytr_aug))]
        node_m = fit_graph_or_set_model(tr_g, 2, seed=seed_s, epochs=60, node_only=True)
        gnn_m = fit_graph_or_set_model(tr_g, 2, seed=seed_s, epochs=60, node_only=False)

        def _eval_cut(Xte_union_full: np.ndarray, reg: str):
            Xte_u = Xte_union_full[:, cut_mask, :]
            Xte_kw = Xte_u[:, :, pos_kw]
            Xte_bal = (Xte_kw / ch_sc[None, None, :]).astype(np.float32)

            A_te = integrate_fixed_peak_table(Xte_u, t_cut, union_waves_nm, peak_defs_22)
            A_te_s = sc_22.transform(A_te)
            store[reg]["22-Peak Area + LR (w/o P01-P02)"].append(
                compute_clf_metrics(y[te], lr_22.predict(A_te_s), lr_22.predict_proba(A_te_s)[:, 1], 2)
            )
            Fte_s = sc_tab.transform(to_binned_flat(Xte_bal, n_bins=120))
            sp = pls.predict(Fte_s).ravel()
            store[reg]["PLS-DA (w/o P01-P02)"].append(compute_clf_metrics(y[te], (sp >= 0.5).astype(int), np.clip(sp, 0, 1), 2))
            store[reg]["SVM-RBF (w/o P01-P02)"].append(compute_clf_metrics(y[te], svm.predict(Fte_s), svm.predict_proba(Fte_s)[:, 1], 2))

            with torch.no_grad():
                _, Xte_al = align_chromatograms_xcorr(Xtr_bal, Xte_bal)
                p1a = torch.softmax(c1a_m(torch.tensor(np.transpose(Xte_al[:, ::8, :], (0, 2, 1)), dtype=torch.float32)), dim=-1).numpy()
                store[reg]["1D-CNN Aligned (w/o P01-P02)"].append(compute_clf_metrics(y[te], np.argmax(p1a, 1), p1a[:, 1], 2))

            te_g = [build_sc_peakchain_graph(Xte_kw[i], t_cut, kw_nm, int(y[te][i]), str(names[te[i]]), ch_sc) for i in range(len(te))]
            store[reg]["Node-Only Peak-Set (w/o P01-P02)"].append(eval_gnn_clf(node_m, te_g, 2))
            store[reg]["SC-PeakChain-GNN (w/o P01-P02)"].append(eval_gnn_clf(gnn_m, te_g, 2))

        _eval_cut(X_asls_full[te][:, :, union_w], "clean")

        rng_d = np.random.default_rng(5000 + split_i)
        d_scales = rng_d.uniform(0.60, 1.40, size=(len(te), 1, 1)).astype(np.float32)
        _eval_cut(online_preprocess_keywaves(X_raw_trim_full[te][:, :, union_w] * d_scales), "dilution_40pct")

        _eval_cut(build_shared_perturbed_channels(X_raw_trim_full[te], t_trim_full, ref_scales_all, union_w, "combined", "medium", 7000 + split_i), "combined_medium")
        _eval_cut(build_shared_perturbed_channels(X_raw_trim_full[te], t_trim_full, ref_scales_all, union_w, "combined", "high", 8000 + split_i), "combined_high")

        if (split_i + 1) % 5 == 0:
            print(f"  [Study 2 Marker-Ablated w/o P01-P02] completed {split_i+1}/15 splits", flush=True)

    summary = {reg: {m: agg_metrics(store[reg][m]) for m in models} for reg in regimes}
    paired = {}
    for reg in ["dilution_40pct", "combined_medium", "combined_high"]:
        ref_l = store[reg]["SC-PeakChain-GNN (w/o P01-P02)"]
        paired[reg] = {m: paired_comparison_stats(ref_l, store[reg][m]) for m in models if m != "SC-PeakChain-GNN (w/o P01-P02)"}
    return {"marker_ablated_summary": summary, "marker_ablated_paired_stats": paired}


# =============================================================================
# STUDY 3: Disentangled 10-Variant Ablation (EXACT SAME 15 Splits & Seeds as Study 1!)
# =============================================================================
def run_disentangled_ablation(X_raw, y, time_raw, wave_axis, names):
    """
    Evaluates 10 cleanly disentangled architectural & feature variants on the EXACT SAME
    15 splits, training seeds (42 + split_i), and Medium/High Combined Drift perturbation
    instances (seeds 7000+split_i and 8000+split_i, identical channel union!) as Study 1,
    guaranteeing Full SC-PeakChain-GNN and Node-Only Peak-Set match Study 1 identically!
    """
    t_mask = (time_raw >= CANONICAL_PREPROC["t_min"]) & (time_raw <= CANONICAL_PREPROC["t_max"])
    t_trim = time_raw[t_mask]
    X_asls_all = np.load(CACHE_DIR / "licorice_real_30_asls.npz", allow_pickle=True)["X_proc"]
    X_raw_trim = X_raw[:, t_mask, :]

    df_peaks = pd.read_csv(RESULTS_DIR / "peaks_uv_characterization_licorice.csv")
    peak_wave_indices = sorted({int(np.argmin(np.abs(wave_axis - float(r["Quant_Wave_nm"])))) for _, r in df_peaks.iterrows()})
    single_ref_idx = int(np.argmin(np.abs(wave_axis - 254.0)))
    svd_grid_w = np.linspace(10, 260, 25, dtype=int)
    w251_idx = int(np.argmin(np.abs(wave_axis - 250.6)))

    variants = [
        ("Single-Wave Chain (251 nm)", dict(single_wave=True, node_only=False, use_coelute_edges=False, use_ratio_edges=False, zero_ratio_edge_feats=False, use_full_bipartite_legacy=False, use_uv_node_feat=False, use_uv_edge_cos=False)),
        ("Node-Only Peak-Set (0 MP)", dict(single_wave=False, node_only=True, use_coelute_edges=True, use_ratio_edges=True, zero_ratio_edge_feats=False, use_full_bipartite_legacy=False, use_uv_node_feat=True, use_uv_edge_cos=True)),
        ("Multi-Wave Intra-Chain Only", dict(single_wave=False, node_only=False, use_coelute_edges=False, use_ratio_edges=False, zero_ratio_edge_feats=False, use_full_bipartite_legacy=False, use_uv_node_feat=True, use_uv_edge_cos=True)),
        ("Legacy Full-Bipartite Graph", dict(single_wave=False, node_only=False, use_coelute_edges=False, use_ratio_edges=False, zero_ratio_edge_feats=False, use_full_bipartite_legacy=True, use_uv_node_feat=False, use_uv_edge_cos=False)),
        ("w/o All UV (Node & Edge)", dict(single_wave=False, node_only=False, use_coelute_edges=True, use_ratio_edges=True, zero_ratio_edge_feats=False, use_full_bipartite_legacy=False, use_uv_node_feat=False, use_uv_edge_cos=False)),
        ("w/o Node UV (Keep Edge Cos)", dict(single_wave=False, node_only=False, use_coelute_edges=True, use_ratio_edges=True, zero_ratio_edge_feats=False, use_full_bipartite_legacy=False, use_uv_node_feat=False, use_uv_edge_cos=True)),
        ("w/o Edge UV Cos (Keep Node UV)", dict(single_wave=False, node_only=False, use_coelute_edges=True, use_ratio_edges=True, zero_ratio_edge_feats=False, use_full_bipartite_legacy=False, use_uv_node_feat=True, use_uv_edge_cos=False)),
        ("w/o Type 2 Ratio Feats (Keep Edges)", dict(single_wave=False, node_only=False, use_coelute_edges=True, use_ratio_edges=True, zero_ratio_edge_feats=True, use_full_bipartite_legacy=False, use_uv_node_feat=True, use_uv_edge_cos=True)),
        ("w/o Type 2 Anchor Edges (Remove)", dict(single_wave=False, node_only=False, use_coelute_edges=True, use_ratio_edges=False, zero_ratio_edge_feats=False, use_full_bipartite_legacy=False, use_uv_node_feat=True, use_uv_edge_cos=True)),
        ("Full SC-PeakChain-GNN", dict(single_wave=False, node_only=False, use_coelute_edges=True, use_ratio_edges=True, zero_ratio_edge_feats=False, use_full_bipartite_legacy=False, use_uv_node_feat=True, use_uv_edge_cos=True)),
    ]

    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)
    store_med = {v[0]: [] for v in variants}
    store_high = {v[0]: [] for v in variants}

    for split_i, (tr, te) in enumerate(rskf.split(np.zeros(len(y)), y)):
        kw_idx, _, _ = select_chromophore_diverse_wavelengths(X_asls_all[tr], y[tr], wave_axis, top_k=5, min_wave_gap=15.0)
        kw_nm = wave_axis[kw_idx]
        ref_scales_all = np.percentile(X_asls_all[tr], 99.5, axis=(0, 1)) + 1e-6

        # Exact same union_w as Study 1 so perturbed Xte_kw is BIT-FOR-BIT IDENTICAL to Study 1!
        union_w = np.array(sorted(set(kw_idx.tolist()) | set(peak_wave_indices) | {single_ref_idx} | set(svd_grid_w.tolist())), dtype=int)
        w_to_pos = {int(w): pos for pos, w in enumerate(union_w)}
        pos_kw = np.array([w_to_pos[int(w)] for w in kw_idx], dtype=int)
        pos_w251 = np.array([w_to_pos[w251_idx]], dtype=int)  # 250.6 nm is peak_wave_indices (P23!) -> always in union_w!

        Xte_union_med = build_shared_perturbed_channels(X_raw_trim[te], t_trim, ref_scales_all, union_w, "combined", "medium", 7000 + split_i)
        Xte_union_high = build_shared_perturbed_channels(X_raw_trim[te], t_trim, ref_scales_all, union_w, "combined", "high", 8000 + split_i)
        Xte_kw_med = Xte_union_med[:, :, pos_kw]
        Xte_kw_high = Xte_union_high[:, :, pos_kw]
        Xte_s1_med = Xte_union_med[:, :, pos_w251]
        Xte_s1_high = Xte_union_high[:, :, pos_w251]

        Xtr_kw = X_asls_all[tr][:, :, kw_idx]
        _, _, ch_sc = balance_channels(Xtr_kw, Xtr_kw)
        ch_sc_s1 = np.percentile(X_asls_all[tr][:, :, [w251_idx]], 98.0, axis=(0, 1)) + 1e-6

        seed_s = 42 + split_i
        Xtr_aug, ytr_aug = in_fold_train_mixup_only(Xtr_kw, y[tr], target_per_class=36, seed=seed_s)
        Xtr_aug_s1, _ = in_fold_train_mixup_only(X_asls_all[tr][:, :, [w251_idx]], y[tr], target_per_class=36, seed=seed_s)

        for vname, cfg in variants:
            g_kw = {k: v for k, v in cfg.items() if k not in ("single_wave", "node_only")}
            if cfg["single_wave"]:
                tr_g = [build_sc_peakchain_graph(Xtr_aug_s1[i], t_trim, np.array([wave_axis[w251_idx]]), int(ytr_aug[i]), f"tr_{i}", ch_sc_s1, **g_kw) for i in range(len(ytr_aug))]
                m = fit_graph_or_set_model(tr_g, 2, seed=seed_s, epochs=60, node_only=cfg["node_only"])
                te_gm = [build_sc_peakchain_graph(Xte_s1_med[i], t_trim, np.array([wave_axis[w251_idx]]), int(y[te][i]), str(names[te[i]]), ch_sc_s1, **g_kw) for i in range(len(te))]
                te_gh = [build_sc_peakchain_graph(Xte_s1_high[i], t_trim, np.array([wave_axis[w251_idx]]), int(y[te][i]), str(names[te[i]]), ch_sc_s1, **g_kw) for i in range(len(te))]
            else:
                tr_g = [build_sc_peakchain_graph(Xtr_aug[i], t_trim, kw_nm, int(ytr_aug[i]), f"tr_{i}", ch_sc, **g_kw) for i in range(len(ytr_aug))]
                m = fit_graph_or_set_model(tr_g, 2, seed=seed_s, epochs=60, node_only=cfg["node_only"])
                te_gm = [build_sc_peakchain_graph(Xte_kw_med[i], t_trim, kw_nm, int(y[te][i]), str(names[te[i]]), ch_sc, **g_kw) for i in range(len(te))]
                te_gh = [build_sc_peakchain_graph(Xte_kw_high[i], t_trim, kw_nm, int(y[te][i]), str(names[te[i]]), ch_sc, **g_kw) for i in range(len(te))]
            store_med[vname].append(eval_gnn_clf(m, te_gm, 2))
            store_high[vname].append(eval_gnn_clf(m, te_gh, 2))

        if (split_i + 1) % 3 == 0 or (split_i + 1) == 15:
            print(f"  [Study 3 Disentangled Ablation] completed {split_i+1}/15 splits", flush=True)

    paired_high = {v[0]: paired_comparison_stats(store_high["Full SC-PeakChain-GNN"], store_high[v[0]]) for v in variants if v[0] != "Full SC-PeakChain-GNN"}
    paired_med = {v[0]: paired_comparison_stats(store_med["Full SC-PeakChain-GNN"], store_med[v[0]]) for v in variants if v[0] != "Full SC-PeakChain-GNN"}
    return {
        "ablation_real_combined_medium": {v[0]: agg_metrics(store_med[v[0]]) for v in variants},
        "ablation_real_combined_high": {v[0]: agg_metrics(store_high[v[0]]) for v in variants},
        "ablation_paired_vs_full_medium": paired_med,
        "ablation_paired_vs_full_high": paired_high,
    }


# =============================================================================
# STUDY 4 (SUPPLEMENTARY S1): Cross-Dataset Retraining Validation on Real Paeonia
# =============================================================================
def run_paeonia_supplementary(X_raw, y, time_raw, wave_axis, names):
    t_mask = (time_raw >= CANONICAL_PREPROC["t_min"]) & (time_raw <= CANONICAL_PREPROC["t_max"])
    t_trim = time_raw[t_mask]
    X_asls_all = np.load(CACHE_DIR / "paeonia_real_30_asls.npz", allow_pickle=True)["X_proc"]
    X_raw_trim = X_raw[:, t_mask, :]

    df_peaks = pd.read_csv(RESULTS_DIR / "peaks_uv_characterization_paeonia.csv")
    peak_defs_16 = [(float(r["RT_min"]), float(r["Quant_Wave_nm"])) for _, r in df_peaks.iterrows()]
    idx_p13 = int(df_peaks.index[df_peaks["Peak_ID"] == "P13"][0])
    peak_w_idx = sorted({int(np.argmin(np.abs(wave_axis - qw))) for _, qw in peak_defs_16})
    single_ref_idx = int(np.argmin(np.abs(wave_axis - 232.0)))
    svd_grid_w = np.linspace(10, 260, 25, dtype=int)

    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)
    models = [
        "Single-Peak P13 (229.8 nm)",
        "16-Peak Area + LR",
        "PLS-DA (Single 232nm)",
        "PLS-DA (CD-KWS 5-Wave)",
        "SVD-3D + PLS-DA",
        "SVM-RBF (CD-KWS)",
        "Random Forest (CD-KWS)",
        "MLP (CD-KWS)",
        "1D-CNN (Raw CD-KWS)",
        "1D-CNN (RT-Aligned)",
        "2D-CNN (DAD Map)",
        "Node-Only Peak-Set (0 MP)",
        "SC-PeakChain-GNN (Ours)",
    ]
    regimes = ["clean", "combined_medium", "combined_high"]
    store = {reg: {m: [] for m in models} for reg in regimes}

    for split_i, (tr, te) in enumerate(rskf.split(np.zeros(len(y)), y)):
        kw_idx, _, _ = select_chromophore_diverse_wavelengths(X_asls_all[tr], y[tr], wave_axis, top_k=5, min_wave_gap=15.0)
        kw_nm = wave_axis[kw_idx]
        ref_scales_all = np.percentile(X_asls_all[tr], 99.5, axis=(0, 1)) + 1e-6

        union_w = np.array(sorted(set(kw_idx.tolist()) | set(peak_w_idx) | {single_ref_idx} | set(svd_grid_w.tolist())), dtype=int)
        w_to_pos = {int(w): pos for pos, w in enumerate(union_w)}
        pos_kw = np.array([w_to_pos[int(w)] for w in kw_idx], dtype=int)
        pos_s1 = np.array([w_to_pos[single_ref_idx]], dtype=int)
        pos_svd = np.array([w_to_pos[int(w)] for w in svd_grid_w], dtype=int)
        union_waves_nm = wave_axis[union_w]

        Xtr_kw = X_asls_all[tr][:, :, kw_idx]
        Xtr_bal, _, ch_sc = balance_channels(Xtr_kw, Xtr_kw)

        A_tr = integrate_fixed_peak_table(X_asls_all[tr], t_trim, wave_axis, peak_defs_16)
        sc_16 = StandardScaler()
        lr_16 = LogisticRegression(C=1.0, max_iter=1000, random_state=42).fit(sc_16.fit_transform(A_tr), y[tr])
        p13_tr = np.log10(A_tr[:, idx_p13] + 1e-6)

        s1_tr = to_binned_flat(X_asls_all[tr][:, :, [single_ref_idx]], n_bins=120)
        sc_s1 = StandardScaler()
        pls_s1 = PLSRegression(n_components=4).fit(sc_s1.fit_transform(s1_tr), y[tr].astype(float))

        Ftr_kw = to_binned_flat(Xtr_bal, n_bins=120)
        sc_kw = StandardScaler()
        Ftr_kw_s = sc_kw.fit_transform(Ftr_kw)
        pls_kw = PLSRegression(n_components=4).fit(Ftr_kw_s, y[tr].astype(float))
        svm_kw = SVC(C=3.0, kernel="rbf", gamma="scale", probability=True, random_state=42).fit(Ftr_kw_s, y[tr])
        rf_kw = RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42, n_jobs=1).fit(Ftr_kw_s, y[tr])

        Ftr_svd = to_binned_flat(X_asls_all[tr][:, :, svd_grid_w], n_bins=60)
        sc_svd = StandardScaler()
        pca_svd = PCA(n_components=min(12, len(tr) - 1), random_state=42)
        Ztr_svd = pca_svd.fit_transform(sc_svd.fit_transform(Ftr_svd))
        pls_svd = PLSRegression(n_components=4).fit(Ztr_svd, y[tr].astype(float))

        seed_s = 42 + split_i
        c1_m, _ = fit_torch_baseline("1dcnn", Xtr_bal, y[tr], seed=seed_s, n_classes=2, epochs=55)
        Xtr_al, _ = align_chromatograms_xcorr(Xtr_bal, Xtr_bal)
        c1a_m, _ = fit_torch_baseline("1dcnn", Xtr_al, y[tr], seed=seed_s, n_classes=2, epochs=55)
        c2_m, _ = fit_torch_baseline("2dcnn", Xtr_bal, y[tr], seed=seed_s, n_classes=2, epochs=55)
        mlp_m, mlp_sc = fit_torch_baseline("mlp", Xtr_bal, y[tr], seed=seed_s, n_classes=2, epochs=55)

        Xtr_aug, ytr_aug = in_fold_train_mixup_only(Xtr_kw, y[tr], target_per_class=36, seed=seed_s)
        tr_g = [build_sc_peakchain_graph(Xtr_aug[i], t_trim, kw_nm, int(ytr_aug[i]), f"tr_{i}", ch_sc) for i in range(len(ytr_aug))]
        node_m = fit_graph_or_set_model(tr_g, 2, seed=seed_s, epochs=60, node_only=True)
        gnn_m = fit_graph_or_set_model(tr_g, 2, seed=seed_s, epochs=60, node_only=False)

        def _eval_pae(Xte_u: np.ndarray, reg: str):
            Xte_kw = Xte_u[:, :, pos_kw]
            Xte_s1 = Xte_u[:, :, pos_s1]
            Xte_svd = Xte_u[:, :, pos_svd]
            Xte_bal = (Xte_kw / ch_sc[None, None, :]).astype(np.float32)

            A_te = integrate_fixed_peak_table(Xte_u, t_trim, union_waves_nm, peak_defs_16)
            store[reg]["Single-Peak P13 (229.8 nm)"].append(fit_eval_1d_threshold(p13_tr, y[tr], np.log10(A_te[:, idx_p13] + 1e-6), y[te]))
            A_te_s = sc_16.transform(A_te)
            store[reg]["16-Peak Area + LR"].append(compute_clf_metrics(y[te], lr_16.predict(A_te_s), lr_16.predict_proba(A_te_s)[:, 1], 2))

            sp1 = pls_s1.predict(sc_s1.transform(to_binned_flat(Xte_s1, n_bins=120))).ravel()
            store[reg]["PLS-DA (Single 232nm)"].append(compute_clf_metrics(y[te], (sp1 >= 0.5).astype(int), np.clip(sp1, 0, 1), 2))

            Fte_kw = to_binned_flat(Xte_bal, n_bins=120)
            Fte_kw_s = sc_kw.transform(Fte_kw)
            spk = pls_kw.predict(Fte_kw_s).ravel()
            store[reg]["PLS-DA (CD-KWS 5-Wave)"].append(compute_clf_metrics(y[te], (spk >= 0.5).astype(int), np.clip(spk, 0, 1), 2))
            store[reg]["SVM-RBF (CD-KWS)"].append(compute_clf_metrics(y[te], svm_kw.predict(Fte_kw_s), svm_kw.predict_proba(Fte_kw_s)[:, 1], 2))
            store[reg]["Random Forest (CD-KWS)"].append(compute_clf_metrics(y[te], rf_kw.predict(Fte_kw_s), rf_kw.predict_proba(Fte_kw_s)[:, 1], 2))

            Zte_svd = pca_svd.transform(sc_svd.transform(to_binned_flat(Xte_svd, n_bins=60)))
            sps = pls_svd.predict(Zte_svd).ravel()
            store[reg]["SVD-3D + PLS-DA"].append(compute_clf_metrics(y[te], (sps >= 0.5).astype(int), np.clip(sps, 0, 1), 2))

            with torch.no_grad():
                pm = torch.softmax(mlp_m(torch.tensor(mlp_sc.transform(Fte_kw), dtype=torch.float32)), dim=-1).numpy()
                store[reg]["MLP (CD-KWS)"].append(compute_clf_metrics(y[te], np.argmax(pm, 1), pm[:, 1], 2))
                p1 = torch.softmax(c1_m(torch.tensor(np.transpose(Xte_bal[:, ::8, :], (0, 2, 1)), dtype=torch.float32)), dim=-1).numpy()
                store[reg]["1D-CNN (Raw CD-KWS)"].append(compute_clf_metrics(y[te], np.argmax(p1, 1), p1[:, 1], 2))
                _, Xte_al = align_chromatograms_xcorr(Xtr_bal, Xte_bal)
                p1a = torch.softmax(c1a_m(torch.tensor(np.transpose(Xte_al[:, ::8, :], (0, 2, 1)), dtype=torch.float32)), dim=-1).numpy()
                store[reg]["1D-CNN (RT-Aligned)"].append(compute_clf_metrics(y[te], np.argmax(p1a, 1), p1a[:, 1], 2))
                p2 = torch.softmax(c2_m(torch.tensor(Xte_bal[:, None, ::8, :], dtype=torch.float32)), dim=-1).numpy()
                store[reg]["2D-CNN (DAD Map)"].append(compute_clf_metrics(y[te], np.argmax(p2, 1), p2[:, 1], 2))

            te_g = [build_sc_peakchain_graph(Xte_kw[i], t_trim, kw_nm, int(y[te][i]), str(names[te[i]]), ch_sc) for i in range(len(te))]
            store[reg]["Node-Only Peak-Set (0 MP)"].append(eval_gnn_clf(node_m, te_g, 2))
            store[reg]["SC-PeakChain-GNN (Ours)"].append(eval_gnn_clf(gnn_m, te_g, 2))

        _eval_pae(X_asls_all[te][:, :, union_w], "clean")
        _eval_pae(build_shared_perturbed_channels(X_raw_trim[te], t_trim, ref_scales_all, union_w, "combined", "medium", 7000 + split_i), "combined_medium")
        _eval_pae(build_shared_perturbed_channels(X_raw_trim[te], t_trim, ref_scales_all, union_w, "combined", "high", 8000 + split_i), "combined_high")

        if (split_i + 1) % 5 == 0:
            print(f"  [Study 4 Supplementary Paeonia] completed {split_i+1}/15 splits", flush=True)

    summary = {reg: {m: agg_metrics(store[reg][m]) for m in models} for reg in regimes}
    per_fold_f1 = {reg: {m: [x["f1"] for x in store[reg][m]] for m in models} for reg in regimes}
    paired = {}
    for reg in ["combined_medium", "combined_high"]:
        ref_l = store[reg]["SC-PeakChain-GNN (Ours)"]
        paired[reg] = {m: paired_comparison_stats(ref_l, store[reg][m]) for m in models if m != "SC-PeakChain-GNN (Ours)"}
    return {"study4_real_paeonia": summary, "study4_per_fold_f1": per_fold_f1, "study4_paired_stats": paired}


# =============================================================================
# STUDY 5 (SUPPLEMENTARY S2): Parent-Disjoint Simulated Spectral Mixing Coefficient Tracking
# =============================================================================
def run_simulated_mixing_supplementary(X_raw, y, time_raw, wave_axis):
    """
    Strictly parent-disjoint 5-fold CV for simulated linear spectral mixing coefficient
    alpha in [0, 1] (NOT gravimetric w/w blends!). Reports BOTH fold-mean ± SD AND pooled
    out-of-fold R^2, RMSEP, and MAE so scatter plots and tables match with zero ambiguity.
    """
    t_mask = (time_raw >= CANONICAL_PREPROC["t_min"]) & (time_raw <= CANONICAL_PREPROC["t_max"])
    t_trim = time_raw[t_mask]
    X_asls_all = np.load(CACHE_DIR / "licorice_real_30_asls.npz", allow_pickle=True)["X_proc"]
    X_raw_trim = X_raw[:, t_mask, :]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    test_ratios_grid = [0.10, 0.20, 0.30, 0.50, 0.70, 0.80, 0.90]
    clf_models = ["PLS-DA", "SVM-RBF", "Random Forest", "1D-CNN", "1D-CNN (Aligned)", "MLP", "Node-Only Peak-Set", "SC-PeakChain-GNN"]
    reg_models = ["PLSR", "SVR-RBF", "Random Forest", "1D-CNN", "Node-Only Peak-Set", "SC-PeakChain-GNN"]

    out_clf = {cond: {m: [] for m in clf_models} for cond in ["clean", "drifted"]}
    out_reg = {cond: {m: [] for m in reg_models} for cond in ["clean", "drifted"]}
    gnn_lod_records = {cond: [] for cond in ["clean", "drifted"]}
    gnn_cm_sum = {cond: np.zeros((3, 3), dtype=int) for cond in ["clean", "drifted"]}
    reg_scatter_records = {cond: {m: {"y_true": [], "y_pred": []} for m in reg_models} for cond in ["clean", "drifted"]}

    def _gen_split(parent_idx, kw_idx, rng, is_train: bool, apply_drift: bool, ref_scales):
        gc_p = parent_idx[y[parent_idx] == 0]
        zgc_p = parent_idx[y[parent_idx] == 1]
        X_src = X_raw_trim if apply_drift else X_asls_all
        Xs, y_cls, y_rat = [], [], []
        if is_train:
            for i in gc_p:
                Xs.append(X_asls_all[i][:, kw_idx]); y_cls.append(0); y_rat.append(0.0)
            for _ in range(24):
                pair = rng.choice(gc_p, size=2, replace=False)
                w = float(rng.uniform(0.25, 0.75))
                Xs.append(w * X_asls_all[pair[0]][:, kw_idx] + (1 - w) * X_asls_all[pair[1]][:, kw_idx]); y_cls.append(0); y_rat.append(0.0)
            for i in zgc_p:
                Xs.append(X_asls_all[i][:, kw_idx]); y_cls.append(1); y_rat.append(1.0)
            for _ in range(24):
                pair = rng.choice(zgc_p, size=2, replace=False)
                w = float(rng.uniform(0.25, 0.75))
                Xs.append(w * X_asls_all[pair[0]][:, kw_idx] + (1 - w) * X_asls_all[pair[1]][:, kw_idx]); y_cls.append(1); y_rat.append(1.0)
            for _ in range(48):
                ig = int(rng.choice(gc_p)); iz = int(rng.choice(zgc_p))
                alpha = float(rng.uniform(0.10, 0.90))
                Xs.append((1.0 - alpha) * X_asls_all[ig][:, kw_idx] + alpha * X_asls_all[iz][:, kw_idx]); y_cls.append(2); y_rat.append(alpha)
            return np.stack(Xs, axis=0).astype(np.float32), np.array(y_cls, int), np.array(y_rat, np.float32)
        else:
            for idx_g in gc_p:
                for _ in range(2):
                    Xs.append(X_src[idx_g][:, kw_idx]); y_cls.append(0); y_rat.append(0.0)
            for idx_z in zgc_p:
                for _ in range(2):
                    Xs.append(X_src[idx_z][:, kw_idx]); y_cls.append(1); y_rat.append(1.0)
            for alpha in test_ratios_grid:
                for p_k in range(len(gc_p)):
                    ig = gc_p[p_k]; iz = zgc_p[(p_k + int(round(alpha * 10))) % len(zgc_p)]
                    Xs.append((1.0 - alpha) * X_src[ig][:, kw_idx] + alpha * X_src[iz][:, kw_idx]); y_cls.append(2); y_rat.append(alpha)
            X_arr = np.stack(Xs, axis=0).astype(np.float32)
            if apply_drift:
                X_arr = apply_realistic_perturbation(
                    X_arr, t_trim, "combined", severity="medium",
                    seed=int(rng.integers(0, 10**6)), ref_channel_scales=ref_scales
                )
                X_arr = online_preprocess_keywaves(X_arr)
            return X_arr, np.array(y_cls, int), np.array(y_rat, np.float32)

    for fold, (tr_p, te_p) in enumerate(skf.split(np.zeros(len(y)), y)):
        kw_idx, _, _ = select_chromophore_diverse_wavelengths(X_asls_all[tr_p], y[tr_p], wave_axis, top_k=5, min_wave_gap=15.0)
        kw_nm = wave_axis[kw_idx]
        ref_scales = np.percentile(X_asls_all[tr_p][:, :, kw_idx], 99.5, axis=(0, 1)) + 1e-6

        Xtr_kw, ytr_c, ytr_r = _gen_split(tr_p, kw_idx, np.random.default_rng(3000 + fold), True, False, ref_scales)
        Xtr_bal, _, ch_sc = balance_channels(Xtr_kw, Xtr_kw)

        tr_gc = [build_sc_peakchain_graph(Xtr_kw[i], t_trim, kw_nm, int(ytr_c[i]), f"trc_{i}", ch_sc, is_regression=False) for i in range(len(ytr_c))]
        tr_gr = [build_sc_peakchain_graph(Xtr_kw[i], t_trim, kw_nm, float(ytr_r[i]), f"trr_{i}", ch_sc, is_regression=True) for i in range(len(ytr_r))]

        gnn_c = fit_graph_or_set_model(tr_gc, 3, seed=300 + fold, epochs=80, is_regression=False, node_only=False)
        node_c = fit_graph_or_set_model(tr_gc, 3, seed=300 + fold, epochs=80, is_regression=False, node_only=True)
        gnn_r = fit_graph_or_set_model(tr_gr, 1, seed=400 + fold, epochs=80, is_regression=True, node_only=False)
        node_r = fit_graph_or_set_model(tr_gr, 1, seed=400 + fold, epochs=80, is_regression=True, node_only=True)

        Ftr = to_binned_flat(Xtr_bal, n_bins=120)
        sc_t = StandardScaler()
        Ftr_s = sc_t.fit_transform(Ftr)
        pls_c = PLSRegression(n_components=6).fit(Ftr_s, np.eye(3)[ytr_c])
        svm_c = SVC(C=5.0, kernel="rbf", gamma="scale", probability=True, random_state=42).fit(Ftr_s, ytr_c)
        rf_c = RandomForestClassifier(n_estimators=150, max_depth=10, random_state=42, n_jobs=1).fit(Ftr_s, ytr_c)

        pls_r = PLSRegression(n_components=6).fit(Ftr_s, ytr_r)
        svr_r = SVR(C=5.0, kernel="rbf", gamma="scale", epsilon=0.02).fit(Ftr_s, ytr_r)
        rf_r = RandomForestRegressor(n_estimators=150, max_depth=10, random_state=42, n_jobs=1).fit(Ftr_s, ytr_r)

        c1_c, _ = fit_torch_baseline("1dcnn", Xtr_bal, ytr_c, seed=300 + fold, n_classes=3, epochs=65, augment=False, is_reg=False)
        Xtr_al, _ = align_chromatograms_xcorr(Xtr_bal, Xtr_bal)
        c1a_c, _ = fit_torch_baseline("1dcnn", Xtr_al, ytr_c, seed=300 + fold, n_classes=3, epochs=65, augment=False, is_reg=False)
        mlp_c, mlp_sc = fit_torch_baseline("mlp", Xtr_bal, ytr_c, seed=300 + fold, n_classes=3, epochs=65, augment=False, is_reg=False)
        c1_r, _ = fit_torch_baseline("1dcnn", Xtr_bal, ytr_r, seed=300 + fold, n_classes=1, epochs=65, augment=False, is_reg=True)

        for cond, do_drift in [("clean", False), ("drifted", True)]:
            Xte_kw, yte_c, yte_r = _gen_split(te_p, kw_idx, np.random.default_rng((4000 if not do_drift else 6000) + fold), False, do_drift, ref_scales)
            Xte_b = (Xte_kw / ch_sc[None, None, :]).astype(np.float32)
            Fte = to_binned_flat(Xte_b, n_bins=120)
            Fte_s = sc_t.transform(Fte)

            sc_p = pls_c.predict(Fte_s)
            exp_p = np.exp(sc_p - sc_p.max(1, keepdims=True))
            out_clf[cond]["PLS-DA"].append(compute_clf_metrics(yte_c, np.argmax(sc_p, 1), exp_p / exp_p.sum(1, keepdims=True), 3))
            out_clf[cond]["SVM-RBF"].append(compute_clf_metrics(yte_c, svm_c.predict(Fte_s), svm_c.predict_proba(Fte_s), 3))
            out_clf[cond]["Random Forest"].append(compute_clf_metrics(yte_c, rf_c.predict(Fte_s), rf_c.predict_proba(Fte_s), 3))

            with torch.no_grad():
                p1 = torch.softmax(c1_c(torch.tensor(np.transpose(Xte_b[:, ::8, :], (0, 2, 1)), dtype=torch.float32)), dim=-1).numpy()
                out_clf[cond]["1D-CNN"].append(compute_clf_metrics(yte_c, np.argmax(p1, 1), p1, 3))
                _, Xte_al = align_chromatograms_xcorr(Xtr_bal, Xte_b)
                p1a = torch.softmax(c1a_c(torch.tensor(np.transpose(Xte_al[:, ::8, :], (0, 2, 1)), dtype=torch.float32)), dim=-1).numpy()
                out_clf[cond]["1D-CNN (Aligned)"].append(compute_clf_metrics(yte_c, np.argmax(p1a, 1), p1a, 3))
                pm = torch.softmax(mlp_c(torch.tensor(mlp_sc.transform(Fte), dtype=torch.float32)), dim=-1).numpy()
                out_clf[cond]["MLP"].append(compute_clf_metrics(yte_c, np.argmax(pm, 1), pm, 3))

            te_gc = [build_sc_peakchain_graph(Xte_kw[i], t_trim, kw_nm, int(yte_c[i]), f"tec_{i}", ch_sc, is_regression=False) for i in range(len(yte_c))]
            out_clf[cond]["Node-Only Peak-Set"].append(eval_gnn_clf(node_c, te_gc, 3))
            gnn_cm_res = eval_gnn_clf(gnn_c, te_gc, 3)
            out_clf[cond]["SC-PeakChain-GNN"].append(gnn_cm_res)
            gnn_cm_sum[cond] += confusion_matrix(gnn_cm_res["y_true"], gnn_cm_res["y_pred"], labels=[0, 1, 2])
            for rt_v, yt_v, yp_v in zip(yte_r, gnn_cm_res["y_true"], gnn_cm_res["y_pred"]):
                gnn_lod_records[cond].append({"true_ratio": round(float(rt_v), 2), "true_cls": int(yt_v), "pred_cls": int(yp_v)})

            for mname, y_p in [
                ("PLSR", np.clip(pls_r.predict(Fte_s).ravel(), 0.0, 1.0)),
                ("SVR-RBF", np.clip(svr_r.predict(Fte_s), 0.0, 1.0)),
                ("Random Forest", np.clip(rf_r.predict(Fte_s), 0.0, 1.0)),
            ]:
                out_reg[cond][mname].append({"r2": float(r2_score(yte_r, y_p)), "rmsep": float(np.sqrt(mean_squared_error(yte_r, y_p))), "mae": float(mean_absolute_error(yte_r, y_p))})
                reg_scatter_records[cond][mname]["y_true"].extend(yte_r.tolist())
                reg_scatter_records[cond][mname]["y_pred"].extend(y_p.tolist())

            with torch.no_grad():
                p1r = torch.sigmoid(c1_r(torch.tensor(np.transpose(Xte_b[:, ::8, :], (0, 2, 1)), dtype=torch.float32)).squeeze(-1)).numpy()
                out_reg[cond]["1D-CNN"].append({"r2": float(r2_score(yte_r, p1r)), "rmsep": float(np.sqrt(mean_squared_error(yte_r, p1r))), "mae": float(mean_absolute_error(yte_r, p1r))})
                reg_scatter_records[cond]["1D-CNN"]["y_true"].extend(yte_r.tolist())
                reg_scatter_records[cond]["1D-CNN"]["y_pred"].extend(p1r.tolist())

            te_gr = [build_sc_peakchain_graph(Xte_kw[i], t_trim, kw_nm, float(yte_r[i]), f"ter_{i}", ch_sc, is_regression=True) for i in range(len(yte_r))]
            for mname, mod_r in [("Node-Only Peak-Set", node_r), ("SC-PeakChain-GNN", gnn_r)]:
                rr = eval_gnn_reg(mod_r, te_gr)
                out_reg[cond][mname].append({"r2": rr["r2"], "rmsep": rr["rmsep"], "mae": rr["mae"]})
                reg_scatter_records[cond][mname]["y_true"].extend(rr["y_true"])
                reg_scatter_records[cond][mname]["y_pred"].extend(rr["y_pred"])

        print(f"  [Study 5 Supplementary Simulated Mixing] fold {fold+1}/5 complete", flush=True)

    lod_summary = {}
    for cond in ["clean", "drifted"]:
        df_l = pd.DataFrame(gnn_lod_records[cond])
        lod_rows = []
        for rat, grp in df_l.groupby("true_ratio"):
            acc_r = float((grp["true_cls"] == grp["pred_cls"]).mean())
            det_blend = float((grp["pred_cls"] == 2).mean()) if (0.0 < rat < 1.0) else acc_r
            lod_rows.append({"ratio": float(rat), "n": int(len(grp)), "correct_rate": acc_r, "blend_flag_rate": det_blend})
        lod_summary[cond] = lod_rows

    reg_summary = {}
    for cond in ["clean", "drifted"]:
        reg_summary[cond] = {}
        for m in reg_models:
            yt_pool = np.array(reg_scatter_records[cond][m]["y_true"])
            yp_pool = np.array(reg_scatter_records[cond][m]["y_pred"])
            reg_summary[cond][m] = {
                "r2_mean": float(np.mean([x["r2"] for x in out_reg[cond][m]])),
                "r2_std": float(np.std([x["r2"] for x in out_reg[cond][m]])),
                "rmsep_mean": float(np.mean([x["rmsep"] for x in out_reg[cond][m]])),
                "rmsep_std": float(np.std([x["rmsep"] for x in out_reg[cond][m]])),
                "mae_mean": float(np.mean([x["mae"] for x in out_reg[cond][m]])),
                "mae_std": float(np.std([x["mae"] for x in out_reg[cond][m]])),
                "pooled_r2": float(r2_score(yt_pool, yp_pool)),
                "pooled_rmsep": float(np.sqrt(mean_squared_error(yt_pool, yp_pool))),
                "pooled_mae": float(mean_absolute_error(yt_pool, yp_pool)),
            }

    clf_summary = {cond: {m: agg_metrics(out_clf[cond][m]) for m in clf_models} for cond in ["clean", "drifted"]}
    return {
        "study_s2_simulated_mixing": {
            "classification": clf_summary,
            "regression": reg_summary,
            "gnn_confusion_matrix": {k: v.tolist() for k, v in gnn_cm_sum.items()},
            "gnn_lod_by_ratio": lod_summary,
            "reg_scatter": reg_scatter_records,
        }
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--studies", type=str, default="1,2,3,4,5", help="Comma-separated study IDs (1..5) or 'merge'")
    parser.add_argument("--threads", type=int, default=2, help="PyTorch CPU threads per process")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    t0 = time.time()
    req = set() if args.studies == "merge" else {int(x.strip()) for x in args.studies.split(",") if x.strip()}
    print(f"=== Running Unified Studies {sorted(req)} (threads={args.threads}) ===", flush=True)

    X_lic_raw = y_lic = names_lic = t_lic_raw = w_lic = None
    if req & {1, 2, 3, 5}:
        lic_r = np.load(CACHE_DIR / "licorice_real_30_raw_down10.npz", allow_pickle=True)
        X_lic_raw, y_lic, names_lic, t_lic_raw, w_lic = lic_r["X_raw"], lic_r["y"], lic_r["names"], lic_r["time_axis"], lic_r["wave_axis"]

    X_pae_raw = y_pae = names_pae = t_pae_raw = w_pae = None
    if 4 in req:
        pae_r = np.load(CACHE_DIR / "paeonia_real_30_raw_down10.npz", allow_pickle=True)
        X_pae_raw, y_pae, names_pae, t_pae_raw, w_pae = pae_r["X_raw"], pae_r["y"], pae_r["names"], pae_r["time_axis"], pae_r["wave_axis"]

    if 1 in req:
        print("\n=== STUDY 1: Unified Primary Licorice + P1 Controls + 5-Type Matrix + OOF Explainability ===", flush=True)
        res1 = run_unified_licorice_study1(X_lic_raw, y_lic, t_lic_raw, w_lic, names_lic)
        for reg, d in res1["study1_real_licorice"].items():
            print(f"  [Licorice {reg}] F1:", {m: round(v["f1_mean"], 3) for m, v in d.items()}, flush=True)
        with open(CACHE_DIR / "v3_study1.json", "w", encoding="utf-8") as f:
            json.dump(res1, f, indent=2)

    if 2 in req:
        print("\n=== STUDY 2: P1 Marker-Ablated Challenge (RT >= 2.00 min, w/o P01 & P02) ===", flush=True)
        res2 = run_marker_ablated_challenge(X_lic_raw, y_lic, t_lic_raw, w_lic, names_lic)
        for reg, d in res2["marker_ablated_summary"].items():
            print(f"  [w/o P01-P02 {reg}] F1:", {m: round(v["f1_mean"], 3) for m, v in d.items()}, flush=True)
        with open(CACHE_DIR / "v3_study2.json", "w", encoding="utf-8") as f:
            json.dump(res2, f, indent=2)

    if 3 in req:
        print("\n=== STUDY 3: Disentangled 10-Variant Architecture Ablation (Exact Shared Splits) ===", flush=True)
        res3 = run_disentangled_ablation(X_lic_raw, y_lic, t_lic_raw, w_lic, names_lic)
        print("  [Ablation Med-Drift F1]:", {k: round(v["f1_mean"], 3) for k, v in res3["ablation_real_combined_medium"].items()}, flush=True)
        print("  [Ablation High-Drift F1]:", {k: round(v["f1_mean"], 3) for k, v in res3["ablation_real_combined_high"].items()}, flush=True)
        with open(CACHE_DIR / "v3_study3.json", "w", encoding="utf-8") as f:
            json.dump(res3, f, indent=2)

    if 4 in req:
        print("\n=== STUDY 4 (SI): Cross-Dataset Retraining on Real Paeonia (BS vs CS) ===", flush=True)
        res4 = run_paeonia_supplementary(X_pae_raw, y_pae, t_pae_raw, w_pae, names_pae)
        for reg, d in res4["study4_real_paeonia"].items():
            print(f"  [Paeonia {reg}] F1:", {m: round(v["f1_mean"], 3) for m, v in d.items()}, flush=True)
        with open(CACHE_DIR / "v3_study4.json", "w", encoding="utf-8") as f:
            json.dump(res4, f, indent=2)

    if 5 in req:
        print("\n=== STUDY 5 (SI): Parent-Disjoint Simulated Spectral Mixing Coefficient Tracking ===", flush=True)
        res5 = run_simulated_mixing_supplementary(X_lic_raw, y_lic, t_lic_raw, w_lic)
        s5 = res5["study_s2_simulated_mixing"]
        print("  [Mixing 3-Class Clean F1]:", {m: round(v["f1_mean"], 3) for m, v in s5["classification"]["clean"].items()}, flush=True)
        print("  [Mixing 3-Class Drifted F1]:", {m: round(v["f1_mean"], 3) for m, v in s5["classification"]["drifted"].items()}, flush=True)
        print("  [Mixing Reg Clean R2/RMSEP(pooled)]:", {m: f"{v['r2_mean']:.3f}({v['pooled_r2']:.3f})/{v['rmsep_mean']:.3f}({v['pooled_rmsep']:.3f})" for m, v in s5["regression"]["clean"].items()}, flush=True)
        print("  [Mixing Reg Drifted R2/RMSEP(pooled)]:", {m: f"{v['r2_mean']:.3f}({v['pooled_r2']:.3f})/{v['rmsep_mean']:.3f}({v['pooled_rmsep']:.3f})" for m, v in s5["regression"]["drifted"].items()}, flush=True)
        with open(CACHE_DIR / "v3_study5.json", "w", encoding="utf-8") as f:
            json.dump(res5, f, indent=2)

    ckpts = [CACHE_DIR / f"v3_study{i}.json" for i in range(1, 6)]
    if all(p.exists() for p in ckpts):
        master = {}
        for p in ckpts:
            with open(p, "r", encoding="utf-8") as f:
                master.update(json.load(f))
        # Verify exact numerical identity between Study 1 and Study 3 Full SC-PeakChain-GNN & Node-Only!
        s1_gnn_h = master["study1_real_licorice"]["combined_high"]["SC-PeakChain-GNN (Ours)"]["f1_mean"]
        s3_gnn_h = master["ablation_real_combined_high"]["Full SC-PeakChain-GNN"]["f1_mean"]
        s1_no_h = master["study1_real_licorice"]["combined_high"]["Node-Only Peak-Set (0 MP)"]["f1_mean"]
        s3_no_h = master["ablation_real_combined_high"]["Node-Only Peak-Set (0 MP)"]["f1_mean"]
        assert abs(s1_gnn_h - s3_gnn_h) < 1e-9, f"Full GNN mismatch Study1 ({s1_gnn_h}) vs Study3 ({s3_gnn_h})"
        assert abs(s1_no_h - s3_no_h) < 1e-9, f"Node-Only mismatch Study1 ({s1_no_h}) vs Study3 ({s3_no_h})"
        master["verified_cross_study_identity"] = {
            "full_gnn_high_f1_study1": s1_gnn_h,
            "full_gnn_high_f1_study3": s3_gnn_h,
            "node_only_high_f1_study1": s1_no_h,
            "node_only_high_f1_study3": s3_no_h,
        }
        master["elapsed_seconds"] = round(time.time() - t0, 1)
        with open(RESULTS_DIR / "master_benchmark_results.json", "w", encoding="utf-8") as f:
            json.dump(master, f, indent=2)
        print(f"\n[VERIFIED 100% IDENTITY] Study1 == Study3 Full GNN ({s1_gnn_h:.4f}) & Node-Only ({s1_no_h:.4f})!", flush=True)
        print(f"MERGED ALL 5 UNIFIED STUDIES -> {RESULTS_DIR / 'master_benchmark_results.json'}!", flush=True)

    print(f"Worker finished Studies {sorted(req)} in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
