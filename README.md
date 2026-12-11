# [AAAI-27] GALA: Global Anchor-Based Label Auditing for Multi-View Classification with Noisy Labels

<p align="center">
  <b>English</b> | <a href="README_zh.md">简体中文</a>
</p>

PyTorch implementation of **GALA**, accepted to **AAAI 2027**.

## Introduction

Multi-view classification methods usually assume clean annotations, while existing noisy-label multi-view methods often rely on neighbor predictions or transition matrices fitted on the same noisy labels. Once the network starts memorizing corrupted labels, those local signals quickly drift.

**GALA** addresses this by maintaining a global class anchor in each view:
- **Global Anchor Construction**: initializes per-view normalized class centers after warm-up and updates them via momentum over low-risk samples.
- **Cross-View Consensus Label Auditing**: compares each sample against its assigned anchor and the nearest competing anchor in every view, then combines the cross-view score with classifier confidence.
- **Adaptive Label Correction & Contrastive Learning**: down-weights suspicious samples, rewrites a label only when the anchor candidate agrees with the classifier prediction, and trains with weighted cross-entropy, cross-view supervised contrastive loss, and prototypical contrastive loss.

<p align="center">
  <img src="assets/GALA.png" width="95%" alt="GALA Framework"/>
</p>

## Code & Datasets

The repository is kept minimal and self-contained:
- `main.py`: training and evaluation entry
- `model.py`: view encoders, shared classifier, global anchors, and audit scoring
- `loss.py`: weighted CE, cross-view SCL, and prototypical contrastive loss
- `data/`: all 6 multi-view datasets used in the paper (`LandUse_21`, `Leaves`, `Scene`, `BBC`, `Mfeat`, `Digit4k`) with IDN noise rates from `0%` to `50%`

## Usage

Install dependencies:
```bash
pip install -r requirements.txt
```

Run GALA on any dataset (5 seeds across all 6 noise ratios by default):
```bash
python main.py --dataset Leaves
python main.py --dataset LandUse_21
python main.py --dataset Scene
python main.py --dataset BBC
python main.py --dataset Mfeat
python main.py --dataset Digit4k
```

For a quick sanity check on a single seed:
```bash
python main.py --dataset Mfeat --noise_ratios 0.50 --seeds 2024
```

## Citation

If this code or dataset package helps your research, please consider citing:
```bibtex
@inproceedings{yang2027gala,
  title     = {{GALA}: Global Anchor-Based Label Auditing for Multi-View Classification with Noisy Labels},
  author    = {Yang, Yuliang and Zhang, Hongzhe and Wang, Huiru},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Contact

Feel free to open an issue or email us if you run into any questions:
- Yuliang Yang: `yangyuliang@bjfu.edu.cn`
- Huiru Wang: `whr2019@bjfu.edu.cn`
