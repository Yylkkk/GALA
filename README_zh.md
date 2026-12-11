# [AAAI-27] GALA: 基于全局锚点标签审计的噪声标签多视角分类

<p align="center">
  <a href="README.md">English</a> | 简体中文
</p>

AAAI 2027 论文 *GALA: Global Anchor-Based Label Auditing for Multi-View Classification with Noisy Labels* 的 PyTorch 代码与数据集仓库。

## 简介

在带实例相关噪声标签（IDN）的多视角分类任务中，随着网络逐渐拟合错标样本，局部近邻预测很容易跟着发生漂移。GALA 在预热结束后为每个视角的每个类别构建归一化的全局类锚点，并仅利用低风险样本做无梯度动量更新；随后在各视角内对比样本到观测类锚点与最近竞争类锚点的相对距离，跨视角平均后与共享分类器置信度结合得到审计分数，用于样本软加权与保守标签改写，并配合加权交叉熵、跨视角监督对比损失和原型对比损失联合训练。

<p align="center">
  <img src="assets/GALA.png" width="95%" alt="GALA 框架图"/>
</p>

## 文件说明

- `main.py`：训练与测试主程序
- `model.py`：各视角编码器、共享分类器、全局锚点更新与审计打分
- `loss.py`：加权交叉熵、跨视角监督对比损失、原型对比损失
- `data/`：论文使用的 6 个多视角数据集（`LandUse_21`、`Leaves`、`Scene`、`BBC`、`Mfeat`、`Digit4k`），含 `0%`–`50%` 六档 IDN 噪声标签

## 运行方式

```bash
pip install -r requirements.txt

python main.py --dataset Leaves
python main.py --dataset LandUse_21
python main.py --dataset Scene
python main.py --dataset BBC
python main.py --dataset Mfeat
python main.py --dataset Digit4k
```

单种子快速测试：
```bash
python main.py --dataset Mfeat --noise_ratios 0.50 --seeds 2024
```

## 引用

```bibtex
@inproceedings{yang2027gala,
  title     = {{GALA}: Global Anchor-Based Label Auditing for Multi-View Classification with Noisy Labels},
  author    = {Yang, Yuliang and Zhang, Hongzhe and Wang, Huiru},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## 联系

- 杨宇亮：`yangyuliang@bjfu.edu.cn`
- 王荟茹：`whr2019@bjfu.edu.cn`
