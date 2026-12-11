# [AAAI-27] GALA: Global Anchor-Based Label Auditing for Multi-View Classification with Noisy Labels

<p align="center">
  English | <a href="README_zh.md">简体中文</a>
</p>

PyTorch implementation for the AAAI 2027 paper *GALA: Global Anchor-Based Label Auditing for Multi-View Classification with Noisy Labels*.

## Overview

In multi-view classification with instance-dependent noisy labels, local neighbor predictions tend to drift once the model starts fitting corrupted annotations. GALA builds a global class anchor in each view after warm-up and updates it via momentum over low-risk samples. Each view compares the distance from a sample to its observed-class anchor against the nearest competing anchor; the cross-view average is combined with classifier confidence into an audit score for soft sample weighting and gated label correction, followed by weighted cross-entropy, cross-view supervised contrastive learning, and prototypical contrastive learning.

<p align="center">
  <img src="assets/GALA.png" width="95%" alt="GALA Framework"/>
</p>

## Files

- `main.py`: training and evaluation script
- `model.py`: view encoders, shared classifier, global anchors, and audit score computation
- `loss.py`: weighted cross-entropy, cross-view supervised contrastive loss, and prototypical contrastive loss
- `data/`: six multi-view benchmarks (`LandUse_21`, `Leaves`, `Scene`, `BBC`, `Mfeat`, `Digit4k`) with IDN rates `0%`–`50%`

## Running

```bash
pip install -r requirements.txt

python main.py --dataset Leaves
python main.py --dataset LandUse_21
python main.py --dataset Scene
python main.py --dataset BBC
python main.py --dataset Mfeat
python main.py --dataset Digit4k
```

Quick single-seed test:
```bash
python main.py --dataset Mfeat --noise_ratios 0.50 --seeds 2024
```

## Citation

```bibtex
@inproceedings{yang2027gala,
  title     = {{GALA}: Global Anchor-Based Label Auditing for Multi-View Classification with Noisy Labels},
  author    = {Yang, Yuliang and Zhang, Hongzhe and Wang, Huiru},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Contact

- Yuliang Yang: `yangyuliang@bjfu.edu.cn`
- Huiru Wang: `whr2019@bjfu.edu.cn`
