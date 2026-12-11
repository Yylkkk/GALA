# GALA: Global Anchor-Based Label Auditing for Multi-View Classification with Noisy Labels

Official PyTorch implementation of **GALA** (*Proceedings of the 41st AAAI Conference on Artificial Intelligence, AAAI 2027*).

**Authors:** Yuliang Yang¹, Hongzhe Zhang², Huiru Wang¹*  
¹ College of Science, Beijing Forestry University  
² School of Software, North University of China  

<p align="center">
  <img src="assets/GALA.png" width="96%" alt="Framework of GALA"/>
</p>

## Overview

**GALA** addresses multi-view classification under instance-dependent noisy supervision:
1. **Global Anchor Construction**: Initializes view-specific normalized class anchors after warm-up and updates them without gradients via exponential moving average (EMA) over low-risk samples $\mathcal{C}_c$.
2. **Cross-View Consensus Label Auditing**: Contrasts each instance's distance to its assigned anchor against the nearest competing anchor in every view and fuses the cross-view average with classifier confidence into a bounded audit score.
3. **Adaptive Label Correction**: Couples soft sample weighting with a conservative per-batch rewriting gate that relabels a flagged instance only when the cross-view anchor candidate agrees with the shared classifier prediction.
4. **Noise-Robust Representation Learning**: Supervises view encoders and the shared classifier with weighted cross-entropy, cross-view supervised contrastive learning ($\mathcal{L}_{\mathrm{scl}}$), and prototypical contrastive learning ($\mathcal{L}_{\mathrm{pcl}}$).

## Repository Structure

- `code/main.py`: GALA training loop and main comparison experiments.
- `code/model.py`: View-specific encoders, shared classifier, global anchors, and cross-view audit score computation.
- `code/loss.py`: Weighted cross-entropy, cross-view supervised contrastive loss, and prototypical contrastive loss.
- `code/rerun_main_bbc_mfeat.py`: Main-table runs on `BBC` and `Mfeat`.
- `code/exp_ablation_full.py`: Component ablation experiments (`Table 2`).
- `code/exp_param_sensitivity.py` & `code/plot_param_sensitivity_2x4.py`: Hyperparameter sensitivity experiments (`Fig. 4`).
- `code/exp_eta_robustness.py`: Robustness under misspecified correction budget $\eta$.
- `code/exp_mechanism_analysis.py`, `code/exp_mechanism_curves.py`, `code/plot_audit_score_distributions.py`, & `code/motivation_figure/plot_fig1_evidence_curve.py`: Audit-score distribution (`Fig. 3`) and noise-detection AUC trajectory (`Fig. 1`).
- `code/exp_tsne_seedwise_panels.py`: t-SNE representation visualization (`Fig. 5`).
- `code/build_cifar10n.py`: Multi-view `CIFAR-10N` benchmark builder with real human `"worst"` annotations.
- `data/` & `prepare_data.py`: Six multi-view benchmarks (`LandUse_21`, `Leaves`, `Scene`, `BBC`, `Mfeat`, `Digit4k`) with clean test splits and IDN rates $\{0\%, 10\%, 20\%, 30\%, 40\%, 50\%\}$.

## Setup & Data Preparation

```bash
python -m pip install -r requirements.txt
python prepare_data.py
```

`prepare_data.py` materializes `NLC-main/dataset/dataset_NLC_AAAI2024/<Dataset>/IDN-<rate>/` using space-saving hard links (or copies where hard links are unsupported).

## Running Experiments

### 1. Main Results (`Table 1`)

```bash
cd code
python main.py \
  --dataset Leaves \
  --data_root ../NLC-main/dataset/dataset_NLC_AAAI2024 \
  --noise_ratios 0.0,0.10,0.20,0.30,0.40,0.50 \
  --seeds 2024,2025,2026,2027,2028
```

Substitute `--dataset` with `LandUse_21`, `Leaves`, `Scene`, `Digit4k`, and run `python rerun_main_bbc_mfeat.py` for `BBC` and `Mfeat`.

### 2. Ablation & Parameter Sensitivity (`Table 2` & `Fig. 4`)

```bash
cd code
python exp_ablation_full.py \
  --data_root ../NLC-main/dataset/dataset_NLC_AAAI2024 \
  --datasets Leaves,LandUse_21,Scene,BBC,Mfeat,Digit4k

python exp_param_sensitivity.py --param all
python plot_param_sensitivity_2x4.py
```

### 3. Real Human Label Noise (`CIFAR-10N`)

```bash
python code/build_cifar10n.py
```

## Citation

```bibtex
@inproceedings{yang2027gala,
  author    = {Yuliang Yang and Hongzhe Zhang and Huiru Wang},
  title     = {{GALA}: Global Anchor-Based Label Auditing for Multi-View Classification with Noisy Labels},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

Released under the [MIT License](LICENSE).
