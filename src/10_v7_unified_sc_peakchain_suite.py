# -*- coding: utf-8 -*-
"""
Step 10 (Unified First-Principles Verification Suite for SC-PeakChain):
Ensures 100% architectural and methodological consistency across EVERY section of the
manuscript using ONE single protagonist model: SC-PeakChain (5-wave CD-KWS + adaptive
peak-apex UV nodes + sparse local peak chains [Type 0 elution + Type 1 co-elution],
3-layer GINEConv, 50,563 params, total-response normalized by default on full RT).

Computes and caches four unified, zero-leakage analyses in ~2-3 min:
  Part A: 3D Representation Stability & Similarity Audit across all 154 real 6-month
          chromatograms (Raw 254 nm vs. Full 309-ch 3D vs. Fixed 24-Peak vs.
          Adaptive 24-Peak vs. zero-shot frozen Spring-trained SC-PeakChain 128-D
          graph embeddings): measures Chemical Class Silhouette vs. Acquisition-Epoch
          Silhouette and Cross-Epoch Same-Class vs. Cross-Class Cosine Similarity.
  Part B: Unified Controlled 5-Factor Perturbation Benchmark (exact same 15 shared
          3x5-fold CV splits as study2) for SC-PeakChain (Default Local T0+T1, Norm),
          SC-PeakChain (Local T0+T1, Raw), and Ablation: w/o edges (Norm).
  Part C: Unified Model Interpretability DIRECTLY on SC-PeakChain (Local T0+T1, Norm):
          OOF Signed Integrated Gradients (unfiltered top 12 peaks), local Type 0 vs.
          Type 1 edge attribution (zero Type 2 inconsistency!), Fidelity+ feature
          masking (10 random controls), and cross-epoch 6-month attention stability.
  Part D: Unified Cross-Botanical Retraining on Real Paeonia (BS vs. CS, n = 30)
          using the exact same SC-PeakChain (Local T0+T1, Norm & Raw).
"""

import sys
import gc
import time
import json
import warnings
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import f1_score, balanced_accuracy_score, silhouette_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

SRC_DIR = Path(__file__).resolve().parent
BASE_DIR = SRC_DIR.parent
CACHE_DIR = BASE_DIR / "cache"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(SRC_DIR))

from sc_peakchain_core import (
    set_global_seed,
    online_preprocess_keywaves,
    apply_realistic_perturbation,
    build_sc_peakchain_graph,
    signed_integrated_gradients_graph,
    evaluate_fidelity_curves,
)


def _load_mod(name, fname):
    spec = importlib.util.spec_from_file_location(name, str(SRC_DIR / fname))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mod02 = _load_mod("mod02", "02_3d_advantage_and_keywave_benchmark.py")
mod03 = _load_mod("mod03", "03_sc_peakchain_gnn_and_benchmarks.py")
mod08 = _load_mod("mod08", "08_longitudinal_6month_validation.py")
mod09 = _load_mod("mod09", "09_v6_adaptive_norm_and_stats.py")

select_chromophore_diverse_wavelengths = mod02.select_chromophore_diverse_wavelengths
balance_channels = mod03.balance_channels
in_fold_train_mixup_only = mod03.in_fold_train_mixup_only
filter_graph_edges = mod08.filter_graph_edges
fit_graph_model = mod08.fit_graph_model
predict_graph_probs = mod08.predict_graph_probs
fit_landmark_references = mod09.fit_landmark_references
extract_landmark_adaptive_table = mod09.extract_landmark_adaptive_table
normalize_3d_per_sample = mod09.normalize_3d_per_sample

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def extract_graph_embeddings(model, graphs):
    """Extract 64-D penultimate learned representation (before final linear head) and native gated-attention weights."""
    model.eval()
    embs = []
    attn_list = []
    with torch.no_grad():
        for g in graphs:
            gd = g.to(DEVICE)
            batch = torch.zeros(gd.num_nodes, dtype=torch.long, device=DEVICE)
            _, att_w, h_nodes = model(gd.x, gd.edge_index, gd.edge_attr, batch, return_attention=True)
            att_pool = torch.sum(h_nodes * att_w.unsqueeze(-1), dim=0, keepdim=True)
            max_pool = torch.max(h_nodes, dim=0, keepdim=True).values
            g_emb = torch.cat([att_pool, max_pool], dim=-1)
            # Penultimate representation: Linear(128->64) -> LayerNorm -> GELU
            h_pen = model.head[:3](g_emb)
            embs.append(h_pen[0].cpu().numpy())
            attn_list.append(att_w.cpu().numpy())
    return np.vstack(embs).astype(np.float32), attn_list


def compute_rep_stability_metrics(Z, y_chem, epoch_labels, ext_mask, standardize=True):
    """
    Evaluate representation stability across the 124 real longitudinal external runs:
      - Chemical Class Silhouette (GC vs ZGC; higher = stronger chemical separation)
      - Technical Epoch Silhouette within ZGC (Winter / Conc~2.4x / Apr16 / Summer; lower = stronger drift invariance)
      - Mean-centered Cross-Epoch Same-Class vs. Cross-Class Cosine Similarity Gap
      - 2D PCA coordinates across all 154 clean runs for direct visual comparison
    """
    Z_proc = StandardScaler().fit_transform(Z) if standardize else (Z - Z.mean(axis=0, keepdims=True))
    n_pc = min(15, Z_proc.shape[0] - 1, Z_proc.shape[1])
    pca_all = PCA(n_components=n_pc, random_state=42)
    Z_pca_all = pca_all.fit_transform(Z_proc)
    var2 = [float(pca_all.explained_variance_ratio_[0] * 100), float(pca_all.explained_variance_ratio_[1] * 100)]

    Z_e_pca = Z_pca_all[ext_mask]
    y_ext = y_chem[ext_mask]
    ep_ext = epoch_labels[ext_mask]
    sil_chem = float(silhouette_score(Z_e_pca, y_ext, metric="cosine"))
    z_m = (y_ext == 1) & np.isin(ep_ext, ["Winter", "Conc_2.4x", "Apr16", "Summer"])
    sil_tech_zgc = float(silhouette_score(Z_e_pca[z_m], ep_ext[z_m], metric="cosine"))

    # Mean-centered cosine similarity (Pearson correlation in feature space) on the 124 external runs
    Zc = Z_proc[ext_mask] - Z_proc[ext_mask].mean(axis=0, keepdims=True)
    Zn = Zc / (np.linalg.norm(Zc, axis=1, keepdims=True) + 1e-12)
    S = Zn @ Zn.T
    same_cross_ep, diff_cls = [], []
    n = len(y_ext)
    for i in range(n):
        for j in range(i + 1, n):
            if y_ext[i] == y_ext[j] and ep_ext[i] != ep_ext[j]:
                same_cross_ep.append(S[i, j])
            elif y_ext[i] != y_ext[j]:
                diff_cls.append(S[i, j])
    mean_same = float(np.mean(same_cross_ep))
    mean_diff = float(np.mean(diff_cls))

    return {
        "sil_chem_ext124": round(sil_chem, 4),
        "sil_tech_zgc_epochs": round(sil_tech_zgc, 4),
        "cos_same_class_cross_epoch": round(mean_same, 4),
        "cos_diff_class": round(mean_diff, 4),
        "cos_separation_gap": round(mean_same - mean_diff, 4),
        "pca2_var_pct": [round(var2[0], 2), round(var2[1], 2)],
        "pca2_coords_all154": Z_pca_all[:, :2].round(4).tolist(),
    }


def main():
    t0 = time.time()
    set_global_seed(42)
    print("=== Step 10: Unified SC-PeakChain (Local T0+T1) First-Principles Suite ===", flush=True)

    # Load 154 clean longitudinal runs + 30 Spring reference runs
    npz = np.load(CACHE_DIR / "licorice_longitudinal_6month_asls.npz", allow_pickle=True)
    X_all_raw = npz["X_proc"]
    y_all = npz["y"]
    flds_all = npz["folders"]
    dup_all = npz["is_dup_train"]
    t_ax = npz["time_axis"]
    w_ax = npz["wave_axis"]
    npz.close()

    peaks_df = pd.read_csv(RESULTS_DIR / "peaks_uv_characterization_licorice.csv").rename(columns={"Quant_Wave_nm": "Lambda_nm"})
    p23_r = peaks_df[peaks_df["Peak_ID"] == "P23"].iloc[0]
    w23_i = int(np.argmin(np.abs(w_ax - float(p23_r["Lambda_nm"]))))
    t23_m = (t_ax >= float(p23_r["RT_min"]) - 0.5) & (t_ax <= float(p23_r["RT_min"]) + 0.5)
    clean_m = (X_all_raw.max(axis=(1, 2)) >= 0.10) & (X_all_raw[:, t23_m, w23_i].max(axis=1) >= 0.10)

    X_c = X_all_raw[clean_m].copy()
    y_c = y_all[clean_m].copy()
    f_c = flds_all[clean_m].copy()
    dup_c = dup_all[clean_m].copy()
    del X_all_raw
    gc.collect()

    tr_npz = np.load(CACHE_DIR / "licorice_real_30_asls.npz", allow_pickle=True)
    X_tr30 = tr_npz["X_proc"].copy()
    y_tr30 = tr_npz["y"].copy()
    tr_npz.close()

    ext_mask = ~dup_c
    ep_lbl = []
    for fld, is_d in zip(f_c, dup_c):
        if is_d:
            ep_lbl.append("Spring_Train")
        elif fld in ("ZGC(2021.12.26)", "ZGC(2021.12.27)", "ZGC(2022.1.3)", "GC(2022.1.9)", "ZGC(2022.1.14)"):
            ep_lbl.append("Winter")
        elif fld in ("ZGC(2022.3.23)", "ZGC(2022.3.30)"):
            ep_lbl.append("Conc_2.4x")
        elif fld in ("ZGZ(2022.04.16)", "ZGC(2022.4.12)"):
            ep_lbl.append("Apr16")
        else:
            ep_lbl.append("Summer")
    ep_lbl = np.array(ep_lbl)

    # =========================================================================
    # PART A: 3D REPRESENTATION STABILITY & SIMILARITY AUDIT (n = 154 REAL RUNS)
    # =========================================================================
    print("\n--- PART A: 3D Representation Stability & Similarity Audit (n=154) ---", flush=True)
    kw_idx, _, _ = select_chromophore_diverse_wavelengths(X_tr30, y_tr30, w_ax, top_k=5, min_wave_gap=15.0)
    sel_waves = w_ax[kw_idx]
    print(f"Spring CD-KWS 5 wavelengths: {[round(float(w), 1) for w in sel_waves]} nm", flush=True)

    # 1) Single-wavelength 254 nm fixed-coordinate vector (binned to 256 points)
    w254 = int(np.argmin(np.abs(w_ax - 254.0)))
    B_bins = 256
    T_use = (X_c.shape[1] // B_bins) * B_bins
    Z_254 = X_c[:, :T_use, w254].reshape(len(X_c), B_bins, -1).mean(axis=2)

    # 2) Full 309-channel 3D fixed-coordinate matrix (64 time x 31 wave bins = 1984 D)
    T64 = (X_c.shape[1] // 64) * 64
    W31 = (X_c.shape[2] // 31) * 31
    Z_full3d = X_c[:, :T64, :W31].reshape(len(X_c), 64, T64 // 64, 31, W31 // 31).mean(axis=(2, 4)).reshape(len(X_c), -1)

    # 3) Fixed & Adaptive 24-Peak Area tables (raw & total-area normalized)
    ref_uv = fit_landmark_references(X_tr30, y_tr30, peaks_df, t_ax)
    A_fix_all, A_adp_all, _, _, _ = extract_landmark_adaptive_table(X_c, peaks_df, ref_uv, t_ax, w_ax, include_early_landmark=True)
    Z_fix24 = np.log1p(1000.0 * A_fix_all)
    Z_adp24 = np.log1p(1000.0 * A_adp_all)
    Z_adp24_norm = np.log1p(100.0 * A_adp_all / (A_adp_all.sum(axis=1, keepdims=True) + 1e-9))

    # 4) Zero-shot Spring-trained SC-PeakChain (Default Local T0+T1, Norm) 128-D Graph Embeddings
    X_tr_kw = X_tr30[:, :, kw_idx]
    X_all_kw = X_c[:, :, kw_idx]
    Xtr_bal, Xall_bal, _ = balance_channels(X_tr_kw, X_all_kw)
    Xtr_n = normalize_3d_per_sample(Xtr_bal)
    Xall_n = normalize_3d_per_sample(Xall_bal)
    ones_sc = np.ones(len(sel_waves), dtype=np.float32)

    all_graphs_t01 = filter_graph_edges(
        [build_sc_peakchain_graph(Xall_n[i], t_ax, sel_waves, int(y_c[i]), f"all_{i}", ones_sc) for i in range(len(Xall_n))],
        keep_types=(0, 1),
    )

    emb_seeds, attn_seeds, prob_seeds_154 = [], [], []
    for s in [42, 43, 44, 45, 46]:
        Xtr_aug, ytr_aug = in_fold_train_mixup_only(Xtr_n, y_tr30, target_per_class=36, seed=s)
        trg_t01 = filter_graph_edges(
            [build_sc_peakchain_graph(Xtr_aug[i], t_ax, sel_waves, int(ytr_aug[i]), f"tr_{i}", ones_sc) for i in range(len(Xtr_aug))],
            keep_types=(0, 1),
        )
        mdl = fit_graph_model(trg_t01, "LocalGNN_T01_50k", seed=s, epochs=60)
        e_s, at_s = extract_graph_embeddings(mdl, all_graphs_t01)
        pr_s = predict_graph_probs(mdl, all_graphs_t01)
        emb_seeds.append(e_s)
        attn_seeds.append(at_s)
        prob_seeds_154.append(pr_s)
        del mdl, trg_t01

    emb_normed = [e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-12) for e in emb_seeds]
    Z_scpc = np.mean(emb_normed, axis=0)
    p_ens_ext = np.mean(np.vstack(prob_seeds_154)[:, ext_mask], axis=0)
    pred_ext = (p_ens_ext >= 0.5).astype(int)
    print(f"  Verify SC-PeakChain (Default Norm) All-124 BalAcc = {balanced_accuracy_score(y_c[ext_mask], pred_ext):.4f}, "
          f"F1 = {f1_score(y_c[ext_mask], pred_ext, average='macro'):.4f}", flush=True)

    rep_audit = {
        "Single_254nm_FixedGrid": compute_rep_stability_metrics(Z_254, y_c, ep_lbl, ext_mask, standardize=True),
        "Full_309ch_3D_FixedGrid": compute_rep_stability_metrics(Z_full3d, y_c, ep_lbl, ext_mask, standardize=True),
        "Fixed_24Peak_Table": compute_rep_stability_metrics(Z_fix24, y_c, ep_lbl, ext_mask, standardize=True),
        "Adaptive_24Peak_Table": compute_rep_stability_metrics(Z_adp24, y_c, ep_lbl, ext_mask, standardize=True),
        "Adaptive_24Peak_Table_Norm": compute_rep_stability_metrics(Z_adp24_norm, y_c, ep_lbl, ext_mask, standardize=True),
        "SC_PeakChain_Default_Norm": compute_rep_stability_metrics(Z_scpc, y_c, ep_lbl, ext_mask, standardize=False),
        "meta_all154": {
            "y": y_c.tolist(),
            "epoch_group": ep_lbl.tolist(),
            "folder": [str(x) for x in f_c],
            "is_train": dup_c.tolist(),
        },
    }
    for rk in ["Single_254nm_FixedGrid", "Full_309ch_3D_FixedGrid", "Fixed_24Peak_Table", "Adaptive_24Peak_Table", "Adaptive_24Peak_Table_Norm", "SC_PeakChain_Default_Norm"]:
        v = rep_audit[rk]
        print(f"  {rk:26s} | ChemSil={v['sil_chem_ext124']:+.3f} | TechSil={v['sil_tech_zgc_epochs']:+.3f} | "
              f"SameEpCos={v['cos_same_class_cross_epoch']:+.3f} | DiffCos={v['cos_diff_class']:+.3f} | Gap={v['cos_separation_gap']:+.3f}", flush=True)

    attn_by_epoch = {}
    for ep_name in ["Spring_Train", "Winter", "Conc_2.4x", "Apr16", "Summer"]:
        idxs = np.where((y_c == 1) & (ep_lbl == ep_name))[0]
        early_shares = []
        for idx in idxs:
            rt_nodes = all_graphs_t01[idx].node_rt_min.numpy()
            aw = np.mean([attn_seeds[si][idx] for si in range(5)], axis=0)
            early_shares.append(float(aw[rt_nodes < 2.0].sum()))
        attn_by_epoch[ep_name] = {
            "n_zgc": int(len(idxs)),
            "early_polar_attn_mean": round(float(np.mean(early_shares)), 4),
            "early_polar_attn_std": round(float(np.std(early_shares)), 4),
            "endogenous_attn_mean": round(float(1.0 - np.mean(early_shares)), 4),
        }
    print("  Cross-epoch ZGC attention share:", attn_by_epoch, flush=True)

    del X_c, all_graphs_t01
    gc.collect()

    # =========================================================================
    # PART B: UNIFIED CONTROLLED 5-FACTOR PERTURBATION BENCHMARK (SC-PEAKCHAIN!)
    # =========================================================================
    print("\n--- PART B: Unified Controlled 5-Factor Perturbation Benchmark (SC-PeakChain Local T0+T1) ---", flush=True)
    raw30_npz = np.load(CACHE_DIR / "licorice_real_30_raw_down10.npz", allow_pickle=True)
    X_raw30_full = raw30_npz["X_raw"]
    t_raw30_full = raw30_npz["time_axis"]
    raw30_npz.close()
    tm_trim = (t_raw30_full >= 1.15) & (t_raw30_full <= 18.50)
    X_raw30_trim = X_raw30_full[:, tm_trim, :].copy()
    t_trim = t_raw30_full[tm_trim].copy()
    del X_raw30_full
    gc.collect()

    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=2026)
    splits = list(rskf.split(X_tr30, y_tr30))

    ptypes = ["rt_nonlinear", "intensity", "noise", "baseline", "combined"]
    sevs = ["low", "medium", "high"]
    part_b_models = ["SC-PeakChain (Default, Norm)", "SC-PeakChain (Raw)", "Ablation: w/o edges (Norm)"]

    b_res = {m: {"clean": [], "dilution_40pct": [], "perturb": {pt: {sv: [] for sv in sevs} for pt in ptypes}} for m in part_b_models}
    b_correct = {m: {"clean": 0, "dilution_40pct": 0, "combined_medium": 0, "combined_high": 0} for m in part_b_models}

    # Repeat-1 OOF collections for Part C (Direct Interpretability on SC-PeakChain Default Norm!)
    oof_r1_folds = []  # list of (model, graphs, ig_dicts)

    for split_i, (tr_i, te_i) in enumerate(splits):
        kw_s, _, _ = select_chromophore_diverse_wavelengths(X_tr30[tr_i], y_tr30[tr_i], w_ax, top_k=5, min_wave_gap=15.0)
        sw_s = w_ax[kw_s]
        Xtr_kw = X_tr30[tr_i][:, :, kw_s]
        Xte_kw_clean = X_tr30[te_i][:, :, kw_s]
        Xtr_bal, _, ch_sc = balance_channels(Xtr_kw, Xte_kw_clean)
        Xtr_n = normalize_3d_per_sample(Xtr_bal)
        ones_s = np.ones(len(sw_s), dtype=np.float32)

        Xtr_aug_n, ytr_aug_n = in_fold_train_mixup_only(Xtr_n, y_tr30[tr_i], target_per_class=36, seed=2026 + split_i)
        trg_n_full = [build_sc_peakchain_graph(Xtr_aug_n[i], t_ax, sw_s, int(ytr_aug_n[i]), f"trn_{i}", ones_s) for i in range(len(Xtr_aug_n))]
        trg_n_t01 = filter_graph_edges(trg_n_full, keep_types=(0, 1))

        Xtr_aug_r, ytr_aug_r = in_fold_train_mixup_only(Xtr_kw, y_tr30[tr_i], target_per_class=36, seed=2026 + split_i)
        trg_r_t01 = filter_graph_edges(
            [build_sc_peakchain_graph(Xtr_aug_r[i], t_ax, sw_s, int(ytr_aug_r[i]), f"trr_{i}", ch_sc) for i in range(len(Xtr_aug_r))],
            keep_types=(0, 1),
        )

        mdl_sc_norm = fit_graph_model(trg_n_t01, "LocalGNN_T01_50k", seed=42 + split_i, epochs=60)
        mdl_sc_raw = fit_graph_model(trg_r_t01, "LocalGNN_T01_50k", seed=42 + split_i, epochs=60)
        mdl_wo_norm = fit_graph_model(trg_n_full, "NodeOnly_50k", seed=42 + split_i, epochs=60)

        def _eval_batch(Xte_kw_in):
            _, Xte_b, _ = balance_channels(Xtr_kw, Xte_kw_in)
            Xte_bn = normalize_3d_per_sample(Xte_b)
            gn_full = [build_sc_peakchain_graph(Xte_bn[i], t_ax, sw_s, int(y_tr30[te_i[i]]), f"ten_{i}", ones_s) for i in range(len(te_i))]
            gn_t01 = filter_graph_edges(gn_full, keep_types=(0, 1))
            gr_t01 = filter_graph_edges(
                [build_sc_peakchain_graph(Xte_kw_in[i], t_ax, sw_s, int(y_tr30[te_i[i]]), f"ter_{i}", ch_sc) for i in range(len(te_i))],
                keep_types=(0, 1),
            )
            return {
                "SC-PeakChain (Default, Norm)": (predict_graph_probs(mdl_sc_norm, gn_t01) >= 0.5).astype(int),
                "SC-PeakChain (Raw)": (predict_graph_probs(mdl_sc_raw, gr_t01) >= 0.5).astype(int),
                "Ablation: w/o edges (Norm)": (predict_graph_probs(mdl_wo_norm, gn_full) >= 0.5).astype(int),
            }, gn_t01

        preds_cl, gn_t01_clean = _eval_batch(Xte_kw_clean)
        for m in part_b_models:
            b_res[m]["clean"].append(float(f1_score(y_tr30[te_i], preds_cl[m], average="macro")))
            b_correct[m]["clean"] += int((preds_cl[m] == y_tr30[te_i]).sum())

        if split_i < 5:
            ig_fold = [signed_integrated_gradients_graph(mdl_sc_norm, g_i, target_class=1, steps=32, device=DEVICE) for g_i in gn_t01_clean]
            oof_r1_folds.append((mdl_sc_norm, gn_t01_clean, ig_fold, te_i))

        # Dilution ±40%
        rng_d = np.random.default_rng(7777 + split_i)
        scales_d = rng_d.uniform(0.60, 1.40, size=(len(te_i), 1, 1)).astype(np.float32)
        preds_dil, _ = _eval_batch(Xte_kw_clean * scales_d)
        for m in part_b_models:
            b_res[m]["dilution_40pct"].append(float(f1_score(y_tr30[te_i], preds_dil[m], average="macro")))
            b_correct[m]["dilution_40pct"] += int((preds_dil[m] == y_tr30[te_i]).sum())

        # 5-type realistic perturbation matrix on raw traces -> canonical online AsLS
        Xte_raw_kw = X_raw30_trim[te_i][:, :, kw_s]
        ref_sc_raw = np.percentile(X_raw30_trim[tr_i][:, :, kw_s], 99.5, axis=(0, 1)) + 1e-6
        for pt in ptypes:
            for sv in sevs:
                seed_p = 90000 + split_i * 100 + ptypes.index(pt) * 10 + sevs.index(sv)
                X_pert_raw = apply_realistic_perturbation(Xte_raw_kw, t_trim, pt, sv, seed=seed_p, ref_channel_scales=ref_sc_raw)
                X_pert_proc = online_preprocess_keywaves(X_pert_raw)
                preds_p, _ = _eval_batch(X_pert_proc)
                for m in part_b_models:
                    b_res[m]["perturb"][pt][sv].append(float(f1_score(y_tr30[te_i], preds_p[m], average="macro")))
                    if pt == "combined" and sv == "medium":
                        b_correct[m]["combined_medium"] += int((preds_p[m] == y_tr30[te_i]).sum())
                    if pt == "combined" and sv == "high":
                        b_correct[m]["combined_high"] += int((preds_p[m] == y_tr30[te_i]).sum())

        if split_i >= 5:
            del mdl_sc_norm
        del mdl_sc_raw, mdl_wo_norm, trg_n_full, trg_n_t01, trg_r_t01
        if (split_i + 1) % 5 == 0:
            print(f"  Completed internal CV repeat {(split_i+1)//5}/3 ({time.time()-t0:.1f}s)", flush=True)

    part_b_summary = {}
    for m in part_b_models:
        part_b_summary[m] = {
            "clean": {"f1_mean": round(float(np.mean(b_res[m]["clean"])), 4), "f1_std": round(float(np.std(b_res[m]["clean"])), 4), "pooled_correct": b_correct[m]["clean"]},
            "dilution_40pct": {"f1_mean": round(float(np.mean(b_res[m]["dilution_40pct"])), 4), "f1_std": round(float(np.std(b_res[m]["dilution_40pct"])), 4), "pooled_correct": b_correct[m]["dilution_40pct"]},
            "perturb": {
                pt: {
                    sv: {"f1_mean": round(float(np.mean(b_res[m]["perturb"][pt][sv])), 4), "f1_std": round(float(np.std(b_res[m]["perturb"][pt][sv])), 4)}
                    for sv in sevs
                }
                for pt in ptypes
            },
            "combined_medium_correct": b_correct[m]["combined_medium"],
            "combined_high_correct": b_correct[m]["combined_high"],
        }
        s = part_b_summary[m]
        print(f"  {m:30s} | Clean={s['clean']['f1_mean']:.3f} | Dil40={s['dilution_40pct']['f1_mean']:.3f} | "
              f"CombMed={s['perturb']['combined']['medium']['f1_mean']:.3f} ({s['combined_medium_correct']}/90) | "
              f"CombHigh={s['perturb']['combined']['high']['f1_mean']:.3f} ({s['combined_high_correct']}/90)", flush=True)

    # =========================================================================
    # PART C: UNIFIED INTERPRETABILITY DIRECTLY ON SC-PEAKCHAIN (LOCAL T0+T1, NORM)
    # =========================================================================
    print("\n--- PART C: Direct Interpretability on SC-PeakChain (Local T0+T1, Norm) ---", flush=True)
    peak_ig_vals = {pid: [] for pid in peaks_df["Peak_ID"]}
    edge_type_abs = {0: 0.0, 1: 0.0}
    wave_pair_abs = {}
    zgc_early_attns = []
    n_nodes_list, n_edges_list = [], []
    fid_folds = []

    for mdl_f, g_list, ig_list, te_i in oof_r1_folds:
        node_abs_scores = [d["node_abs_ig"] for d in ig_list]
        fid_folds.append(evaluate_fidelity_curves(mdl_f, g_list, node_abs_scores, k_fracs=(0.0, 0.05, 0.10, 0.20, 0.30, 0.50), n_rand_trials=10, device=DEVICE))
        for g, igd, gi in zip(g_list, ig_list, te_i):
            rt_nodes = g.node_rt_min.numpy()
            wv_nodes = g.node_wave_nm.numpy()
            n_ig = igd["node_signed_ig"]
            e_abs = igd["edge_abs_ig"]
            aw = igd["attention"]
            n_nodes_list.append(int(g.num_nodes))
            n_edges_list.append(int(g.edge_index.size(1)))
            if int(y_tr30[gi]) == 1:
                zgc_early_attns.append(float(aw[rt_nodes < 2.0].sum()))
            for ni in range(len(rt_nodes)):
                diffs = np.abs(peaks_df["RT_min"].values - rt_nodes[ni])
                best_p = int(np.argmin(diffs))
                if diffs[best_p] <= 0.16:
                    peak_ig_vals[str(peaks_df.iloc[best_p]["Peak_ID"])].append(float(n_ig[ni]))
            ei = g.edge_index.numpy()
            et_arr = g.edge_type.numpy()
            for k_e in range(ei.shape[1]):
                et = int(et_arr[k_e])
                if et in edge_type_abs:
                    edge_type_abs[et] += float(e_abs[k_e])
                w1 = int(round(float(wv_nodes[ei[0, k_e]])))
                w2 = int(round(float(wv_nodes[ei[1, k_e]])))
                key_wp = f"{min(w1, w2)}-{max(w1, w2)}"
                wave_pair_abs[key_wp] = wave_pair_abs.get(key_wp, 0.0) + float(e_abs[k_e])

    # Pool Fidelity+ across the 5 Repeat-1 folds (weighted equally since each fold has n=6)
    fid_summary = {}
    for fi_idx in range(len(fid_folds[0])):
        frac_val = fid_folds[0][fi_idx]["mask_fraction"]
        fid_summary[f"{frac_val:.2f}"] = {
            "top_prob_mean": round(float(np.mean([ff[fi_idx]["top_masked_prob_mean"] for ff in fid_folds])), 4),
            "top_acc_mean": round(float(np.mean([ff[fi_idx]["top_masked_acc_mean"] for ff in fid_folds])), 4),
            "rand_prob_mean": round(float(np.mean([ff[fi_idx]["rand_masked_prob_mean"] for ff in fid_folds])), 4),
            "rand_acc_mean": round(float(np.mean([ff[fi_idx]["rand_masked_acc_mean"] for ff in fid_folds])), 4),
        }

    et_tot = edge_type_abs[0] + edge_type_abs[1] + 1e-12
    et_pct = {
        "Type0_IntraWave_Elution_pct": round(100.0 * edge_type_abs[0] / et_tot, 2),
        "Type1_CrossWave_Coelution_pct": round(100.0 * edge_type_abs[1] / et_tot, 2),
    }

    peak_ig_rows = []
    for _, r in peaks_df.iterrows():
        pid = str(r["Peak_ID"])
        vals = peak_ig_vals[pid]
        if len(vals) > 0:
            peak_ig_rows.append({
                "Peak_ID": pid,
                "RT_min": float(r["RT_min"]),
                "Lambda_nm": float(r["Lambda_nm"]),
                "n_matched_nodes": len(vals),
                "signed_ig_mean": round(float(np.mean(vals)), 5),
                "signed_ig_sum": round(float(np.sum(vals)), 5),
                "abs_ig_mean": round(float(np.mean(np.abs(vals))), 5),
            })
    peak_ig_rows.sort(key=lambda d: abs(d["signed_ig_mean"]), reverse=True)
    pd.DataFrame(peak_ig_rows).to_csv(RESULTS_DIR / "v7_sc_peakchain_signed_ig_peaks.csv", index=False)

    print(f"  SC-PeakChain local graph size: {np.mean(n_nodes_list):.1f} nodes, {np.mean(n_edges_list):.1f} local edges", flush=True)
    print(f"  Local edge attribution share: {et_pct}", flush=True)
    print(f"  Top-8 peaks by |Signed IG|: {[(r['Peak_ID'], r['signed_ig_mean']) for r in peak_ig_rows[:8]]}", flush=True)
    print(f"  Fidelity+ @ 10% mask: Top={fid_summary['0.10']['top_prob_mean']:.3f} (acc {fid_summary['0.10']['top_acc_mean']:.3f}) "
          f"vs Rand={fid_summary['0.10']['rand_prob_mean']:.3f} (acc {fid_summary['0.10']['rand_acc_mean']:.3f})", flush=True)

    oof_r1_folds.clear()
    gc.collect()

    # =========================================================================
    # PART D: UNIFIED CROSS-BOTANICAL PAEONIA RETRAINING (SC-PEAKCHAIN!)
    # =========================================================================
    print("\n--- PART D: Unified Paeonia (BS vs CS, n=30) Cross-Botanical Retraining ---", flush=True)
    pae_proc_npz = np.load(CACHE_DIR / "paeonia_real_30_asls.npz", allow_pickle=True)
    X_pae = pae_proc_npz["X_proc"]
    y_pae = pae_proc_npz["y"]
    t_pae = pae_proc_npz["time_axis"]
    w_pae = pae_proc_npz["wave_axis"]
    pae_proc_npz.close()

    pae_raw_npz = np.load(CACHE_DIR / "paeonia_real_30_raw_down10.npz", allow_pickle=True)
    X_pae_raw_full = pae_raw_npz["X_raw"]
    t_pae_raw_full = pae_raw_npz["time_axis"]
    pae_raw_npz.close()
    tm_p = (t_pae_raw_full >= 1.15) & (t_pae_raw_full <= 18.50)
    X_pae_raw = X_pae_raw_full[:, tm_p, :].copy()
    t_pae_trim = t_pae_raw_full[tm_p].copy()
    del X_pae_raw_full
    gc.collect()

    pae_splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=2026).split(X_pae, y_pae))
    pae_models = ["SC-PeakChain (Default, Norm)", "SC-PeakChain (Raw)"]
    pae_f1 = {m: {"clean": [], "medium": [], "high": []} for m in pae_models}
    pae_cor = {m: {"clean": 0, "medium": 0, "high": 0} for m in pae_models}

    for si, (tri, tei) in enumerate(pae_splits):
        kw_p, _, _ = select_chromophore_diverse_wavelengths(X_pae[tri], y_pae[tri], w_pae, top_k=5, min_wave_gap=15.0)
        sw_p = w_pae[kw_p]
        Xtr_p = X_pae[tri][:, :, kw_p]
        Xte_p = X_pae[tei][:, :, kw_p]
        Xtr_pb, _, ch_p = balance_channels(Xtr_p, Xte_p)
        Xtr_pn = normalize_3d_per_sample(Xtr_pb)
        ones_p = np.ones(len(sw_p), dtype=np.float32)

        Xa_n, ya_n = in_fold_train_mixup_only(Xtr_pn, y_pae[tri], target_per_class=36, seed=3026 + si)
        gn_tr = filter_graph_edges([build_sc_peakchain_graph(Xa_n[i], t_pae, sw_p, int(ya_n[i]), f"pn_{i}", ones_p) for i in range(len(Xa_n))], keep_types=(0, 1))
        mdl_pn = fit_graph_model(gn_tr, "LocalGNN_T01_50k", seed=42 + si, epochs=60)

        Xa_r, ya_r = in_fold_train_mixup_only(Xtr_p, y_pae[tri], target_per_class=36, seed=3026 + si)
        gr_tr = filter_graph_edges([build_sc_peakchain_graph(Xa_r[i], t_pae, sw_p, int(ya_r[i]), f"pr_{i}", ch_p) for i in range(len(Xa_r))], keep_types=(0, 1))
        mdl_pr = fit_graph_model(gr_tr, "LocalGNN_T01_50k", seed=42 + si, epochs=60)

        def _eval_pae(Xte_in, cond_k):
            _, Xb, _ = balance_channels(Xtr_p, Xte_in)
            Xbn = normalize_3d_per_sample(Xb)
            g_n = filter_graph_edges([build_sc_peakchain_graph(Xbn[i], t_pae, sw_p, int(y_pae[tei[i]]), f"pen_{i}", ones_p) for i in range(len(tei))], keep_types=(0, 1))
            g_r = filter_graph_edges([build_sc_peakchain_graph(Xte_in[i], t_pae, sw_p, int(y_pae[tei[i]]), f"per_{i}", ch_p) for i in range(len(tei))], keep_types=(0, 1))
            pn = (predict_graph_probs(mdl_pn, g_n) >= 0.5).astype(int)
            pr = (predict_graph_probs(mdl_pr, g_r) >= 0.5).astype(int)
            pae_f1["SC-PeakChain (Default, Norm)"][cond_k].append(float(f1_score(y_pae[tei], pn, average="macro")))
            pae_cor["SC-PeakChain (Default, Norm)"][cond_k] += int((pn == y_pae[tei]).sum())
            pae_f1["SC-PeakChain (Raw)"][cond_k].append(float(f1_score(y_pae[tei], pr, average="macro")))
            pae_cor["SC-PeakChain (Raw)"][cond_k] += int((pr == y_pae[tei]).sum())

        _eval_pae(Xte_p, "clean")
        Xte_raw_p = X_pae_raw[tei][:, :, kw_p]
        ref_sc_p = np.percentile(X_pae_raw[tri][:, :, kw_p], 99.5, axis=(0, 1)) + 1e-6
        for cond_k, sv in [("medium", "medium"), ("high", "high")]:
            Xp_r = apply_realistic_perturbation(Xte_raw_p, t_pae_trim, "combined", sv, seed=70000 + si * 50 + (0 if sv == "medium" else 20), ref_channel_scales=ref_sc_p)
            Xp_p = online_preprocess_keywaves(Xp_r)
            _eval_pae(Xp_p, cond_k)
        del mdl_pn, mdl_pr, gn_tr, gr_tr

    pae_summary = {}
    for m in pae_models:
        pae_summary[m] = {
            ck: {
                "f1_mean": round(float(np.mean(pae_f1[m][ck])), 4),
                "f1_std": round(float(np.std(pae_f1[m][ck])), 4),
                "pooled_correct": pae_cor[m][ck],
            }
            for ck in ["clean", "medium", "high"]
        }
        ps = pae_summary[m]
        print(f"  Paeonia {m:28s} | Clean={ps['clean']['f1_mean']:.3f} | Med={ps['medium']['f1_mean']:.3f} ({ps['medium']['pooled_correct']}/90) | High={ps['high']['f1_mean']:.3f} ({ps['high']['pooled_correct']}/90)", flush=True)

    out = {
        "partA_representation_stability_154": rep_audit,
        "partA_cross_epoch_zgc_attention": attn_by_epoch,
        "partB_unified_controlled_perturbation": part_b_summary,
        "partC_unified_interpretability_local_gnn": {
            "mean_nodes": round(float(np.mean(n_nodes_list)), 2),
            "mean_local_edges": round(float(np.mean(n_edges_list)), 2),
            "edge_type_attribution_pct": et_pct,
            "wave_pair_attribution_abs": {k: round(v, 4) for k, v in sorted(wave_pair_abs.items(), key=lambda x: -x[1])},
            "zgc_early_polar_attn_oof": {
                "mean": round(float(np.mean(zgc_early_attns)), 4),
                "std": round(float(np.std(zgc_early_attns)), 4),
                "min": round(float(np.min(zgc_early_attns)), 4),
                "max": round(float(np.max(zgc_early_attns)), 4),
            },
            "top_peaks_signed_ig": peak_ig_rows[:15],
            "fidelity_plus_curves": fid_summary,
        },
        "partD_unified_paeonia_retraining": pae_summary,
    }
    out_p = RESULTS_DIR / "v7_unified_sc_peakchain_results.json"
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved unified v7 results to {out_p.name} in {(time.time()-t0)/60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
