# -*- coding: utf-8 -*-
"""
Step 12: Mechanistic Decomposition of the 0.846 -> 0.973 Leap on Real Six-Month Data (n = 124)

Directly answers the core chemometrics / analytical-chemistry question:
When moving from Adaptive 24-Peak LR (BalAcc = 0.846) to Peak-Centric NodeOnly / SC-PeakChain
(BalAcc = 0.973) on the real 124 longitudinal chromatograms, which exact factors drive the gain?

Isolates all 5 candidate factors independently under identical Spring-trained (n=30) -> Real External
(n=124) zero-shot protocols (seeds 42-46, 5-seed ensemble), on BOTH Full-RT (1.15-18.50 min) and
Early-Marker-Excluded (RT >= 2.00 min):
  Block A — Classifier Nonlinearity & Enriched Features on the EXACT SAME Adaptive 24/22-Peak Table:
            LR (L2), LR (L1-sparse), SVM-RBF, Random Forest, MLP (~50k, with Mixup),
            and Enriched Adaptive Table (+ 5-band Peak-Apex UV + FWHM) with LR / RF / MLP (Raw & Norm).
  Block B — Node-Internal Feature Ablation on Equal-Parameter (~50k) NodeOnly & SC-PeakChain (T0+T1):
            Full 12-D baseline vs. w/o Peak-Apex UV (5D), w/o Peak Shape (FWHM+Asym, 2D),
            w/o Relative Height h_rel (1D), w/o Absolute Amp (h,a, 2D), w/o RT (1D), w/o Wave λ (1D),
            Coords+Amp Only [RT,λ,h,a] (no h_rel/shape/UV), UV+λ+h_rel Only (RT-free & scale-free),
            and Peak-Apex UV Only (5D).
  Block C — Set Pooling Mechanism Ablation on NodeOnly_50k:
            Gated Attention + Max (default) vs. Gated Attention Only vs. Max Only vs. Mean Only.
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
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from torch_geometric.nn import global_max_pool, global_mean_pool
from torch_geometric.utils import softmax as pyg_softmax

warnings.filterwarnings("ignore")

SRC_DIR = Path(__file__).resolve().parent
BASE_DIR = SRC_DIR.parent
CACHE_DIR = BASE_DIR / "cache"
RESULTS_DIR = BASE_DIR / "results"
sys.path.insert(0, str(SRC_DIR))

from sc_peakchain_core import set_global_seed, build_sc_peakchain_graph

_spec2 = importlib.util.spec_from_file_location("mod02", str(SRC_DIR / "02_3d_advantage_and_keywave_benchmark.py"))
_mod02 = importlib.util.module_from_spec(_spec2); _spec2.loader.exec_module(_mod02)
select_chromophore_diverse_wavelengths = _mod02.select_chromophore_diverse_wavelengths

_spec3 = importlib.util.spec_from_file_location("mod03", str(SRC_DIR / "03_sc_peakchain_gnn_and_benchmarks.py"))
_mod03 = importlib.util.module_from_spec(_spec3); _spec3.loader.exec_module(_mod03)
balance_channels = _mod03.balance_channels
in_fold_train_mixup_only = _mod03.in_fold_train_mixup_only

_spec8 = importlib.util.spec_from_file_location("mod08", str(SRC_DIR / "08_longitudinal_6month_validation.py"))
_mod08 = importlib.util.module_from_spec(_spec8); _spec8.loader.exec_module(_mod08)
filter_graph_edges = _mod08.filter_graph_edges
fit_graph_model = _mod08.fit_graph_model
predict_graph_probs = _mod08.predict_graph_probs
eval_metrics = _mod08.eval_metrics

_spec9 = importlib.util.spec_from_file_location("mod09", str(SRC_DIR / "09_v6_adaptive_norm_and_stats.py"))
_mod09 = importlib.util.module_from_spec(_spec9); _spec9.loader.exec_module(_mod09)
fit_landmark_references = _mod09.fit_landmark_references
extract_landmark_adaptive_table = _mod09.extract_landmark_adaptive_table
normalize_3d_per_sample = _mod09.normalize_3d_per_sample
summarize_subsets = _mod09.summarize_subsets

SEEDS = [42, 43, 44, 45, 46]


# =============================================================================
# Tabular MLP (~50k params) trained with identical AdamW + Cosine + Mixup
# =============================================================================
class TabularMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 160, dropout: float = 0.20):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        return self.net(x)


def fit_tabular_mlp(Ftr: np.ndarray, y_tr: np.ndarray, Fte: np.ndarray, seeds=SEEDS, use_mixup: bool = True):
    sc = StandardScaler().fit(Ftr)
    Xtr_s = sc.transform(Ftr).astype(np.float32)
    Xte_s = sc.transform(Fte).astype(np.float32)
    probs_s = []
    for s in seeds:
        set_global_seed(s)
        if use_mixup:
            rng = np.random.default_rng(s + 1000)
            xs, ys = [Xtr_s], [y_tr]
            for c in (0, 1):
                idx = np.where(y_tr == c)[0]
                need = max(36 - len(idx), 0)
                if need > 0:
                    i1 = rng.choice(idx, size=need, replace=True)
                    i2 = rng.choice(idx, size=need, replace=True)
                    lam = rng.uniform(0.15, 0.85, size=(need, 1)).astype(np.float32)
                    xs.append(lam * Xtr_s[i1] + (1.0 - lam) * Xtr_s[i2])
                    ys.append(np.full(need, c, dtype=np.int64))
            X_use = np.vstack(xs)
            y_use = np.concatenate(ys)
        else:
            X_use, y_use = Xtr_s, y_tr

        mdl = TabularMLP(X_use.shape[1], hidden_dim=160, dropout=0.20)
        opt = torch.optim.AdamW(mdl.parameters(), lr=2.0e-3, weight_decay=2.0e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=60)
        loss_fn = nn.CrossEntropyLoss()
        xt = torch.tensor(X_use, dtype=torch.float32)
        yt = torch.tensor(y_use, dtype=torch.long)
        mdl.train()
        for _ in range(60):
            perm = torch.randperm(len(xt))
            for b0 in range(0, len(xt), 24):
                bi = perm[b0:b0 + 24]
                opt.zero_grad()
                loss = loss_fn(mdl(xt[bi]), yt[bi])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
                opt.step()
            sch.step()
        mdl.eval()
        with torch.no_grad():
            p = torch.softmax(mdl(torch.tensor(Xte_s, dtype=torch.float32)), dim=-1)[:, 1].numpy()
        probs_s.append(p)
    return np.vstack(probs_s)


# =============================================================================
# Pooling-Ablated NodeOnly (~50k params)
# =============================================================================
class NodeOnlyPoolAblatedNet(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 74, pool_mode: str = "att_max", dropout: float = 0.20, alpha_res: float = 0.15):
        super().__init__()
        self.pool_mode = pool_mode
        self.dropout = dropout
        self.alpha_res = alpha_res
        H = hidden_dim
        self.node_enc = nn.Sequential(nn.Linear(in_dim, H), nn.LayerNorm(H), nn.GELU())
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Linear(H, H), nn.LayerNorm(H), nn.GELU(), nn.Linear(H, H))
            for _ in range(3)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(H) for _ in range(3)])
        self.att_gate = nn.Sequential(nn.Linear(H, H // 2), nn.Tanh(), nn.Linear(H // 2, 1))
        head_in = H * 2 if pool_mode == "att_max" else H
        self.head = nn.Sequential(
            nn.Linear(head_in, H), nn.LayerNorm(H), nn.GELU(), nn.Dropout(dropout), nn.Linear(H, 2)
        )

    def forward(self, x, edge_index, edge_attr, batch):
        h0 = self.node_enc(x)
        h = h0
        for blk, norm in zip(self.blocks, self.norms):
            out = F.dropout(F.gelu(norm(blk(h))), p=self.dropout, training=self.training)
            h = (1.0 - self.alpha_res) * (h + out) + self.alpha_res * h0

        n_graphs = int(batch.max().item()) + 1
        if self.pool_mode == "mean_only":
            g_emb = global_mean_pool(h, batch, size=n_graphs)
        elif self.pool_mode == "max_only":
            g_emb = global_max_pool(h, batch, size=n_graphs)
        elif self.pool_mode == "att_only":
            aw = pyg_softmax(self.att_gate(h).squeeze(-1), batch)
            ap = torch.zeros((n_graphs, h.size(1)), device=h.device, dtype=h.dtype)
            ap.index_add_(0, batch, h * aw.unsqueeze(-1))
            g_emb = ap
        else:  # att_max
            aw = pyg_softmax(self.att_gate(h).squeeze(-1), batch)
            ap = torch.zeros((n_graphs, h.size(1)), device=h.device, dtype=h.dtype)
            ap.index_add_(0, batch, h * aw.unsqueeze(-1))
            mp = global_max_pool(h, batch, size=n_graphs)
            g_emb = torch.cat([ap, mp], dim=-1)
        return self.head(g_emb)


def fit_pool_model(train_graphs, pool_mode: str, seed: int = 42, epochs: int = 60):
    set_global_seed(seed)
    m = NodeOnlyPoolAblatedNet(in_dim=train_graphs[0].x.shape[1], hidden_dim=74, pool_mode=pool_mode)
    loader = DataLoader(train_graphs, batch_size=24, shuffle=True)
    opt = torch.optim.AdamW(m.parameters(), lr=2.0e-3, weight_decay=2.0e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss()
    m.train()
    for _ in range(epochs):
        for batch in loader:
            opt.zero_grad()
            loss = loss_fn(m(batch.x, batch.edge_index, batch.edge_attr, batch.batch), batch.y.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
            opt.step()
        sch.step()
    m.eval()
    return m


def mask_node_features(graphs, zero_cols):
    if not zero_cols:
        return graphs
    out = []
    for g in graphs:
        g2 = g.clone()
        x2 = g2.x.clone()
        x2[:, zero_cols] = 0.0
        g2.x = x2
        out.append(g2)
    return out


def extract_adaptive_peak_uv(X_mat, RT_adp, sel_idx, t_ax):
    """Extract L2-normalized 5-band peak-apex UV vectors at each adaptive peak RT."""
    N, P = RT_adp.shape
    K = len(sel_idx)
    UV = np.zeros((N, P, K), dtype=np.float64)
    for i in range(N):
        X5 = X_mat[i][:, sel_idx]
        for p in range(P):
            ti = int(np.argmin(np.abs(t_ax - RT_adp[i, p])))
            sl = slice(max(0, ti - 1), min(len(t_ax), ti + 2))
            v = X5[sl, :].mean(axis=0)
            UV[i, p, :] = v / (np.linalg.norm(v) + 1e-8)
    return UV.reshape(N, P * K)


def compact_row(sub_out):
    a = sub_out["All_124"]
    return {
        "BalAcc": round(a["ens_bal_acc"], 4),
        "F1": round(a["ens_f1"], 4),
        "AUC": round(a["ens_auc"], 4),
        "GC_Spec": round(a["ens_spec_gc"], 4),
        "ZGC_Sens": round(a["ens_sens_zgc"], 4),
        "Win30_F1": round(sub_out["Win30"]["ens_f1"], 4),
        "Conc18_Acc": round(sub_out["Conc18"]["ens_acc"], 4),
        "Apr16_Acc": round(sub_out["Apr16_15"]["ens_acc"], 4),
        "Sum30_F1": round(sub_out["Sum30"]["ens_f1"], 4),
    }


def main():
    torch.set_num_threads(1)
    t0 = time.time()
    print("=" * 84, flush=True)
    print("STEP 12: REAL-124 MECHANISTIC DECOMPOSITION OF THE 0.846 -> 0.973 LEAP", flush=True)
    print("=" * 84, flush=True)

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

    tr_npz = np.load(CACHE_DIR / "licorice_real_30_asls.npz", allow_pickle=True)
    X_tr_orig = tr_npz["X_proc"].copy()
    y_tr_orig = tr_npz["y"].copy()
    tr_npz.close()
    del tr_npz
    gc.collect()

    ext_idx = np.where(~dup_c)[0]
    X_ext_orig = X_c[ext_idx]
    y_ext = y_c[ext_idx]
    f_ext = f_c[ext_idx]

    # Exact CD-KWS wavelengths on Spring training cohort
    sel_idx_full, _, _ = select_chromophore_diverse_wavelengths(X_tr_orig, y_tr_orig, w_ax, top_k=5)
    sel_w_full = w_ax[sel_idx_full]
    t_e5_m = t_ax >= 2.00
    sel_idx_e5, _, _ = select_chromophore_diverse_wavelengths(X_tr_orig[:, t_e5_m, :], y_tr_orig, w_ax, top_k=5)
    sel_w_e5 = w_ax[sel_idx_e5]
    print(f"CD-KWS Full-RT: {np.round(sel_w_full, 1).tolist()} | RT>=2.0: {np.round(sel_w_e5, 1).tolist()}", flush=True)

    # Extract Adaptive 24-Peak & 22-Peak tables (bit-for-bit identical to 09_v6)
    ref_uv_orig = fit_landmark_references(X_tr_orig, y_tr_orig, peaks_df, t_ax)
    _, A_tr_full, H_tr_full, RT_tr_full, FW_tr_full = extract_landmark_adaptive_table(
        X_tr_orig, peaks_df, ref_uv_orig, t_ax, w_ax, include_early_landmark=True
    )
    _, A_ext_full, H_ext_full, RT_ext_full, FW_ext_full = extract_landmark_adaptive_table(
        X_ext_orig, peaks_df, ref_uv_orig, t_ax, w_ax, include_early_landmark=True
    )
    _, A_tr_e5, _, RT_tr_e5, FW_tr_e5 = extract_landmark_adaptive_table(
        X_tr_orig, peaks_df, ref_uv_orig, t_ax, w_ax, include_early_landmark=False
    )
    _, A_ext_e5, _, RT_ext_e5, FW_ext_e5 = extract_landmark_adaptive_table(
        X_ext_orig, peaks_df, ref_uv_orig, t_ax, w_ax, include_early_landmark=False
    )

    UV_tr_full = extract_adaptive_peak_uv(X_tr_orig, RT_tr_full, sel_idx_full, t_ax)
    UV_ext_full = extract_adaptive_peak_uv(X_ext_orig, RT_ext_full, sel_idx_full, t_ax)
    UV_tr_e5 = extract_adaptive_peak_uv(X_tr_orig, RT_tr_e5[:, 2:], sel_idx_e5, t_ax)
    UV_ext_e5 = extract_adaptive_peak_uv(X_ext_orig, RT_ext_e5[:, 2:], sel_idx_e5, t_ax)

    out_all = {"blockA_adaptive_table_classifiers": {}, "blockB_node_feature_ablation": {}, "blockC_pooling_ablation": {}}

    # =========================================================================
    # BLOCK A: Same Adaptive 24/22-Peak Table — Linear vs Nonlinear & Enriched
    # =========================================================================
    print("\n--- BLOCK A: SAME ADAPTIVE 24/22-PEAK TABLE (LINEAR vs. NONLINEAR & UV/SHAPE ENRICHED) ---", flush=True)
    for regime, Atr, Ate, FWtr, FWte, UVtr, UVte in [
        ("Full_RT_24Peak", A_tr_full, A_ext_full, FW_tr_full, FW_ext_full, UV_tr_full, UV_ext_full),
        ("RTge2_22Peak", A_tr_e5[:, 2:], A_ext_e5[:, 2:], FW_tr_e5[:, 2:], FW_ext_e5[:, 2:], UV_tr_e5, UV_ext_e5),
    ]:
        out_all["blockA_adaptive_table_classifiers"][regime] = {}
        print(f"\n  [{regime}]", flush=True)
        for norm_flag, ntag in [(False, "Raw"), (True, "Norm")]:
            if norm_flag:
                Atr_p = Atr / (Atr.sum(axis=1, keepdims=True) + 1e-9)
                Ate_p = Ate / (Ate.sum(axis=1, keepdims=True) + 1e-9)
                Ftr = np.log1p(100.0 * Atr_p)
                Fte = np.log1p(100.0 * Ate_p)
            else:
                Ftr = np.log1p(1000.0 * Atr)
                Fte = np.log1p(1000.0 * Ate)

            # Enriched table: Areas + 5-band Apex UV + FWHM
            Ftr_enr = np.hstack([Ftr, UVtr, FWtr * 10.0])
            Fte_enr = np.hstack([Fte, UVte, FWte * 10.0])

            sc = StandardScaler().fit(Ftr)
            Xtr_s, Xte_s = sc.transform(Ftr), sc.transform(Fte)

            # 1. L2 LR (exact v6 baseline)
            lr = LogisticRegression(C=1.0, max_iter=1000).fit(Xtr_s, y_tr_orig)
            p_lr = lr.predict_proba(Xte_s)[:, 1][None, :]

            # 2. L1 Sparse LR
            lr_l1 = LogisticRegression(penalty="l1", solver="liblinear", C=1.0, max_iter=1000, random_state=42).fit(Xtr_s, y_tr_orig)
            p_l1 = lr_l1.predict_proba(Xte_s)[:, 1][None, :]
            if regime == "Full_RT_24Peak":
                pids_all = peaks_df["Peak_ID"].tolist()
                nz = [(pids_all[j], round(float(lr_l1.coef_[0, j]), 3)) for j in range(len(pids_all)) if abs(lr_l1.coef_[0, j]) > 1e-4]
                print(f"      [LR-L1 ({ntag}) non-zero weights]: {nz}", flush=True)

            # 3. SVM-RBF
            svm = SVC(C=2.0, gamma="scale", probability=True, random_state=42).fit(Xtr_s, y_tr_orig)
            p_svm = svm.predict_proba(Xte_s)[:, 1][None, :]

            # 4. Random Forest (5-seed ensemble)
            rf_models = [RandomForestClassifier(n_estimators=300, random_state=s).fit(Ftr, y_tr_orig) for s in SEEDS]
            p_rf = np.vstack([m.predict_proba(Fte)[:, 1] for m in rf_models])
            if regime == "Full_RT_24Peak":
                pids_all = peaks_df["Peak_ID"].tolist()
                imp = np.mean([m.feature_importances_ for m in rf_models], axis=0)
                top5_rf = [(pids_all[j], round(float(imp[j]), 3)) for j in np.argsort(imp)[::-1][:5]]
                print(f"      [RF ({ntag}) top-5 feature importances]: {top5_rf}", flush=True)

            # 5. Nonlinear MLP (~50k params, 5-seed ensemble + Mixup matching NodeOnly)
            p_mlp = fit_tabular_mlp(Ftr, y_tr_orig, Fte, seeds=SEEDS, use_mixup=True)

            # 6. Enriched (+Apex UV +FWHM) with LR, RF, MLP
            sc_e = StandardScaler().fit(Ftr_enr)
            p_enr_lr = LogisticRegression(C=1.0, max_iter=1000).fit(sc_e.transform(Ftr_enr), y_tr_orig).predict_proba(sc_e.transform(Fte_enr))[:, 1][None, :]
            p_enr_rf = np.vstack([
                RandomForestClassifier(n_estimators=300, random_state=s).fit(Ftr_enr, y_tr_orig).predict_proba(Fte_enr)[:, 1]
                for s in SEEDS
            ])
            p_enr_mlp = fit_tabular_mlp(Ftr_enr, y_tr_orig, Fte_enr, seeds=SEEDS, use_mixup=True)

            for mname, probs in [
                (f"Adap_Table + LR-L2 ({ntag})", p_lr),
                (f"Adap_Table + LR-L1 ({ntag})", p_l1),
                (f"Adap_Table + SVM-RBF ({ntag})", p_svm),
                (f"Adap_Table + RF ({ntag})", p_rf),
                (f"Adap_Table + MLP-50k ({ntag})", p_mlp),
                (f"Adap_Table+UV+FWHM + LR ({ntag})", p_enr_lr),
                (f"Adap_Table+UV+FWHM + RF ({ntag})", p_enr_rf),
                (f"Adap_Table+UV+FWHM + MLP ({ntag})", p_enr_mlp),
            ]:
                sub, _, _, _ = summarize_subsets(y_ext, f_ext, probs)
                r = compact_row(sub)
                out_all["blockA_adaptive_table_classifiers"][regime][mname] = r
                print(
                    f"    {mname:34s} | BalAcc={r['BalAcc']:.3f}  F1={r['F1']:.3f}  AUC={r['AUC']:.3f}  "
                    f"Win={r['Win30_F1']:.2f}  Conc18={r['Conc18_Acc']:.2f}  Sum={r['Sum30_F1']:.2f}",
                    flush=True,
                )

    # =========================================================================
    # BLOCK B & C: Node-Internal Feature Ablation & Pooling Ablation on Real 124
    # =========================================================================
    # Node feature layout [12]:
    #   0: rt_norm | 1: wave_norm | 2: log1p(h_bal) | 3: log1p(10*a_bal) |
    #   4: log1p(rel_h) | 5: 10*fwhm_norm | 6: log(asym) | 7..11: uv_unit(5)
    ablations = [
        ("Full_12D_Baseline", []),
        ("wo_PeakApex_UV (drop 7..11)", [7, 8, 9, 10, 11]),
        ("wo_Peak_Shape (drop FWHM,Asym)", [5, 6]),
        ("wo_Rel_Height_hrel (drop 4)", [4]),
        ("wo_Abs_Amp_ha (drop 2,3)", [2, 3]),
        ("wo_RT_Coord (drop 0)", [0]),
        ("wo_Wave_Coord (drop 1)", [1]),
        ("PeakTable_Info_Only [RT,λ,h,a]", [4, 5, 6, 7, 8, 9, 10, 11]),
        ("CoordFree_ScaleFree [λ,h_rel,UV]", [0, 2, 3, 5, 6]),
        ("UV_Only [5D UV unit vec]", [0, 1, 2, 3, 4, 5, 6]),
    ]

    regimes_bc = [
        ("Full_RT_Norm", X_tr_orig[:, :, sel_idx_full], X_ext_orig[:, :, sel_idx_full], t_ax, sel_w_full, True),
        ("Full_RT_Raw", X_tr_orig[:, :, sel_idx_full], X_ext_orig[:, :, sel_idx_full], t_ax, sel_w_full, False),
        ("RTge2_Raw", X_tr_orig[:, t_e5_m, :][:, :, sel_idx_e5], X_ext_orig[:, t_e5_m, :][:, :, sel_idx_e5], t_ax[t_e5_m], sel_w_e5, False),
    ]

    print("\n--- BLOCK B: NODE-INTERNAL FEATURE ABLATION (REAL 124 RUNS, 5-SEED ENSEMBLE) ---", flush=True)
    for rname, Xtr_kw, Xte_kw, t_c, sel_w, norm_flag in regimes_bc:
        print(f"\n  [{rname}]", flush=True)
        out_all["blockB_node_feature_ablation"][rname] = {}
        out_all["blockC_pooling_ablation"][rname] = {}

        Xtr_bal, Xte_bal, ch_sc = balance_channels(Xtr_kw, Xte_kw)
        if norm_flag:
            Xtr_bal = normalize_3d_per_sample(Xtr_bal)
            Xte_bal = normalize_3d_per_sample(Xte_bal)
        ones_sc = np.ones(len(sel_w), dtype=np.float32)

        # Prebuild exact graphs ONCE for all 5 seeds & test set
        if norm_flag:
            te_full = [build_sc_peakchain_graph(Xte_bal[i], t_c, sel_w, float(y_ext[i]), f"te_{i}", ones_sc) for i in range(len(Xte_bal))]
        else:
            te_full = [build_sc_peakchain_graph(Xte_kw[i], t_c, sel_w, float(y_ext[i]), f"te_{i}", ch_sc) for i in range(len(Xte_kw))]
        te_t01 = filter_graph_edges(te_full, keep_types=(0, 1))

        tr_full_by_seed, tr_t01_by_seed = {}, {}
        target_pc = max(36, int(np.sum(y_tr_orig == 0)) + 12)
        for s in SEEDS:
            if norm_flag:
                Xtr_aug, ytr_aug = in_fold_train_mixup_only(Xtr_bal, y_tr_orig, target_per_class=target_pc, seed=s)
                trg = [build_sc_peakchain_graph(Xtr_aug[i], t_c, sel_w, float(ytr_aug[i]), f"tr_{i}", ones_sc) for i in range(len(Xtr_aug))]
            else:
                Xtr_aug, ytr_aug = in_fold_train_mixup_only(Xtr_kw, y_tr_orig, target_per_class=target_pc, seed=s)
                trg = [build_sc_peakchain_graph(Xtr_aug[i], t_c, sel_w, float(ytr_aug[i]), f"tr_{i}", ch_sc) for i in range(len(Xtr_aug))]
            tr_full_by_seed[s] = trg
            tr_t01_by_seed[s] = filter_graph_edges(trg, keep_types=(0, 1))

        # Run Block B on BOTH NodeOnly_50k and SC-PeakChain (LocalGNN_T01_50k)
        for arch in ["NodeOnly_50k", "LocalGNN_T01_50k"]:
            out_all["blockB_node_feature_ablation"][rname][arch] = {}
            print(f"   >> {arch}:", flush=True)
            for aname, zcols in ablations:
                teg_use = mask_node_features(te_t01 if arch == "LocalGNN_T01_50k" else te_full, zcols)
                ps_list = []
                for s in SEEDS:
                    trg_src = tr_t01_by_seed[s] if arch == "LocalGNN_T01_50k" else tr_full_by_seed[s]
                    trg_use = mask_node_features(trg_src, zcols)
                    mdl = fit_graph_model(trg_use, arch, seed=s, epochs=60)
                    ps_list.append(predict_graph_probs(mdl, teg_use))
                    del mdl
                sub, _, _, _ = summarize_subsets(y_ext, f_ext, np.vstack(ps_list))
                r = compact_row(sub)
                out_all["blockB_node_feature_ablation"][rname][arch][aname] = r
                print(
                    f"      {aname:34s} | BalAcc={r['BalAcc']:.3f}  F1={r['F1']:.3f}  AUC={r['AUC']:.3f}  "
                    f"Win={r['Win30_F1']:.2f}  Conc18={r['Conc18_Acc']:.2f}  Sum={r['Sum30_F1']:.2f}",
                    flush=True,
                )

        # Run Block C: Pooling Ablation on NodeOnly_50k (Full 12D)
        print(f"   >> Pooling Ablation (NodeOnly_50k, Full 12D):", flush=True)
        for pmode in ["att_max", "att_only", "max_only", "mean_only"]:
            ps_list = []
            for s in SEEDS:
                mdl = fit_pool_model(tr_full_by_seed[s], pool_mode=pmode, seed=s, epochs=60)
                ps_list.append(predict_graph_probs(mdl, te_full))
                del mdl
            sub, _, _, _ = summarize_subsets(y_ext, f_ext, np.vstack(ps_list))
            r = compact_row(sub)
            out_all["blockC_pooling_ablation"][rname][pmode] = r
            print(
                f"      Pool={pmode:29s} | BalAcc={r['BalAcc']:.3f}  F1={r['F1']:.3f}  AUC={r['AUC']:.3f}  "
                f"Win={r['Win30_F1']:.2f}  Conc18={r['Conc18_Acc']:.2f}  Sum={r['Sum30_F1']:.2f}",
                flush=True,
            )

        del te_full, te_t01, tr_full_by_seed, tr_t01_by_seed
        gc.collect()

    out_all["elapsed_seconds"] = round(time.time() - t0, 1)
    out_path = RESULTS_DIR / "real124_node_feature_decomposition.json"
    out_path.write_text(json.dumps(out_all, indent=2), encoding="utf-8")
    print(f"\n[DONE in {out_all['elapsed_seconds']}s] Saved: {out_path.name}", flush=True)


if __name__ == "__main__":
    main()
