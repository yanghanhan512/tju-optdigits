# 手写数字位置偏移对照实验

项目使用 UCI Optdigits 的原始训练、测试划分，以 NumPy 实现两种神经网络，比较有无一像素平移增强的四组设置。每组运行三个种子。

## 复现

在本目录使用 Python 3.12。

```powershell
python -m pip install numpy==2.3.5
python experiment.py --check-only
python experiment.py
```

首次运行会从 [UCI 数据集页面](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) 对应的官方数据包下载两份原始数据。如已本地取得数据，将 `optdigits.tra` 和 `optdigits.tes` 放入 `data/` 或使用 `--data-dir`。重新运行可用 `--output-dir results_reproduced` 保留当前结果。

- `results/runs.csv` 为 12 次训练的按方向准确率（%）与纯训练耗时（秒）。
- `results/metrics.json` 记录数据文件校验值、聚合结果、增强增益区间和训练损失。
- `results/predictions.npz` 的每种模型按「种子、测试视图、原始测试样本」组织，形状为 3 × 9 × 1797。视图顺序见 CSV 表头，`labels` 是原始标签。

本次运行环境为 Windows 11、Intel Core i7-1165G7、Python 3.12.14 和 NumPy 2.3.5。`requirements.txt` 是实验复现所需依赖。

数据使用条款见 [UCI Optdigits](https://doi.org/10.24432/C50P49)。
