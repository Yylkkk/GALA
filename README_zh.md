# [AAAI-27] GALA: 基于全局锚点标签审计的噪声标签多视角分类

<p align="center">
  <a href="README.md">English</a> | <b>简体中文</b>
</p>

**GALA**（*Global Anchor-Based Label Auditing for Multi-View Classification with Noisy Labels*，**AAAI 2027** 录用论文）官方 PyTorch 代码与数据集仓库。

## 方法简介

实际场景中的多视角数据往往带有实例相关噪声标签（IDN）。已有方法大多依赖模型自身或近邻样本的预测来甄别错标，但随着网络逐渐记忆错误标签，局部近邻预测也会跟着漂移。

**GALA** 从类级全局结构出发解决这一问题：
- **全局类锚点构建**：预热阶段后在每个视角内提取归一化类均值作为全局锚点，后续仅用低风险样本按动量（EMA）无梯度更新，避免个别错标带偏参考系。
- **跨视角共识标签审计**：在每个视角内对比样本到观测类锚点与最近竞争类锚点的相对距离，跨视角取平均后与共享分类器置信度融合得到审计分数。
- **自适应标签校正与抗噪表征学习**：对高风险样本做软降权，仅当“跨视角锚点候选类”与“分类器预测类”一致时才保守改写标签，并结合加权交叉熵、跨视角监督对比损失与原型对比损失联合训练。

<p align="center">
  <img src="assets/GALA.png" width="95%" alt="GALA 框架图"/>
</p>

## 目录结构

仓库只保留最核心的模型代码与实验数据，开箱即用：
- `main.py`：训练与评估主程序
- `model.py`：各视角编码器、共享分类器、全局锚点更新与审计打分
- `loss.py`：加权交叉熵、跨视角监督对比损失、原型对比损失
- `data/`：论文使用的全部 6 个多视角数据集（`LandUse_21`、`Leaves`、`Scene`、`BBC`、`Mfeat`、`Digit4k`），已包含 `0%`–`50%` 六档 IDN 噪声标签

## 快速运行

安装依赖：
```bash
pip install -r requirements.txt
```

直接运行任意数据集（默认跑完 5 个随机种子、`0%`–`50%` 全部噪声率）：
```bash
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

如果这份代码或整理好的多视角噪声数据集对你有帮助，欢迎引用：
```bibtex
@inproceedings{yang2027gala,
  title     = {{GALA}: Global Anchor-Based Label Auditing for Multi-View Classification with Noisy Labels},
  author    = {Yang, Yuliang and Zhang, Hongzhe and Wang, Huiru},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## 联系方式

如有问题欢迎提 Issue 或邮件联系：
- 杨宇亮：`yangyuliang@bjfu.edu.cn`
- 王荟茹：`whr2019@bjfu.edu.cn`
