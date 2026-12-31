# SC-PeakChain

Official code implementation of **SC-PeakChain**, a peak-centric graph representation framework for three-dimensional liquid chromatography with diode array detection (3D HPLC–DAD / UPLC–DAD) data, accompanying the manuscript:

> **SC-PeakChain: Integrating Peak-Apex UV Profiles and Local Elution Relationships for Robust Analysis of Three-Dimensional HPLC–DAD Data**  
> Xiyou Li, Yufeng Chen, Linhua Qiu, Ruoxi Li, Xiaoqian Liu, Jiezhu Feng, Kairui Tang, Guotao Chen, Denglang Zou, Lingxian Liu, and Liangliang He

---

## Overview

SC-PeakChain converts each baseline-corrected 3D spectro-chromatogram $\mathbf{X} \in \mathbb{R}^{T \times W}$ into an alignment-free local peak-relation graph $G = (V, E_{\text{local}})$ through three stages:

1. **Chromophore-Diverse Key-Wavelength Selection (CD-KWS)**: Selects five complementary UV wavelengths from full-spectrum DAD channels to preserve differential chromophore coverage while reducing spectral dimensionality.
2. **Peak-Level Spectral and Chromatographic Node Encoding**: Independently detects peaks per wavelength trace without retention-time alignment or predefined peak lists, encoding each node as a 12-dimensional vector combining the $L_2$-normalized five-wavelength peak-apex UV profile with seven chromatographic descriptors (normalized retention time, wavelength, peak height, area, relative height, FWHM, and asymmetry).
3. **Local Elution-Relation Graph Modeling**: Connects consecutive intra-wavelength peaks (Type 0 elution chains) and cross-wavelength coeluting peaks within $\pm 0.16\text{ min}$ (Type 1 coelution links) with 9-dimensional edge features, processed by a three-layer GINEConv network with residual projections and gated attention + max pooling.

---

## Repository Structure

```text
SC-PeakChain/
├── README.md
├── LICENSE
├── requirements.txt
└── src/
    ├── sc_peakchain_core.py                     # Core preprocessing, CD-KWS, peak detection, graph builder, GINEConv & NodeOnly models, IG/Fidelity+
    ├── 01_extract_real_data_and_uv_spectra.py   # Reference chromatogram preprocessing and UV peak characterization
    ├── 02_3d_advantage_and_keywave_benchmark.py # Single-wavelength vs. Full-3D vs. CD-KWS coverage & compression benchmarks
    ├── 03_sc_peakchain_gnn_and_benchmarks.py    # Internal 3×5-fold CV perturbations, 10-variant ablation, and Paeonia retraining
    ├── 07_cross_month_external_validation.py    # Peak-height threshold sensitivity and cross-month external checks
    ├── 08_longitudinal_6month_validation.py     # Six-month archive QC and longitudinal evaluation
    ├── 09_v6_adaptive_norm_and_stats.py         # Adaptive peak matching, 3-epoch transfer, 5-fold lot-grouped CV, bootstrap/McNemar stats
    ├── 10_v7_unified_sc_peakchain_suite.py      # Unified representation stability, attention audit, and Fidelity+ node masking
    ├── 11_v8_supplements_and_stress_tests.py    # Intensity-scaling sweep (0.20×–4.00×) and early-marker insertion tests
    ├── 12_real124_node_feature_decomposition.py # Five-factor mechanistic ablation (classifier, normalization, UV, shape, pooling)
    ├── 04g_ac_style_fig1.py                     # Figure 1 plotting script
    ├── 04h_ac_style_fig2.py                     # Figure 2 plotting script
    ├── 04i_ac_style_fig3.py                     # Figure 3 plotting script
    ├── 04j_ac_style_fig4.py                     # Figure 4 plotting script
    ├── 04k_ac_style_fig5.py                     # Figure 5 plotting script
    ├── 04l_ac_style_fig6.py                     # Figure 6 plotting script
    └── 04m_ac_style_figS1_S2.py                 # Supporting Figures S1 and S2 plotting script
```

---

## Installation

Python 3.9+ with PyTorch and PyTorch Geometric is recommended:

```bash
pip install -r requirements.txt
```

For GPU-accelerated PyTorch / PyTorch Geometric wheels matching your CUDA toolkit, follow the official [PyTorch](https://pytorch.org/get-started/locally/) and [PyG](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html) installation guides.

---

## Usage

Place preprocessed 3D chromatogram matrices (`*.npz`, shape `[N, T, W]`) in `cache/` following `src/01_extract_real_data_and_uv_spectra.py`, then run the workflow scripts in order:

```bash
python src/02_3d_advantage_and_keywave_benchmark.py
python src/03_sc_peakchain_gnn_and_benchmarks.py
python src/08_longitudinal_6month_validation.py
python src/09_v6_adaptive_norm_and_stats.py
python src/10_v7_unified_sc_peakchain_suite.py
python src/11_v8_supplements_and_stress_tests.py
python src/12_real124_node_feature_decomposition.py
```

Raw UPLC–DAD chromatogram archives and experimental datasets are available from the corresponding authors upon reasonable request.

---

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.
