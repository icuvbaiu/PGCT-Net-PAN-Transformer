# PGCT-Net: 面向无监督高光谱去马赛克与全色融合的 PAN 引导交叉注意力 Transformer

<p align="center">
  <img src="https://img.shields.io/badge/PyTorch-2.10%2B-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/CUDA-12.8%20%7C%20RTX%205070%20Ti-76B900?logo=nvidia&logoColor=white" alt="CUDA">
  <img src="https://img.shields.io/badge/Dataset-CAVE%2016--Band-0284C7" alt="Dataset">
  <img src="https://img.shields.io/badge/License-MIT-15803D" alt="License">
</p>

> **PGCT-Net (PAN-Guided Cross-Attention Transformer)** 针对快照式多光谱滤光阵列（MSFA）与全色图像（PAN）的无监督融合去马赛克任务，结合**周期相位对齐亚像素分支**、**PAN 引导移位窗口交叉注意力（PG-WCA）**、**门控深度卷积前馈（GDFN）**以及**物理一致性与相位等变自监督训练框架**，在不接触任何高光谱真值（GT）的前提下，在 CAVE 16 波段数据集上取得 **38.276 dB PSNR**、**0.9762 SSIM** 与 **6.416° SAM**（相比课程基线 CNN 提升 **+3.340 dB**，光谱角误差降低 **34.3%**），512×512 全图推理仅需 **27.8 ms**。

📄 **[阅读完整 7 页 IEEE 双栏中文论文 (PGCT_Net_Paper.pdf)](./paper/PGCT_Net_Paper.pdf)** &nbsp;|&nbsp; 📊 **[下载 12 页课程汇报 PPT (PGCT_Net_课程汇报.pptx)](./paper/PGCT_Net_%E8%AF%BE%E7%A8%8B%E6%B1%87%E6%8A%A5.pptx)**

---

## 1. 效果概览与核心方法

<p align="center">
  <img src="./paper/figures/fig1_teaser.png" width="95%" alt="PGCT-Net Overview">
</p>

### 为什么基线与普通大模型容易“退化”？
1. **结构错位与感受野不足**：直接对 `PixelUnshuffle(4)` 做 8 倍双线性插值会忽略 $4\times 4$ MSFA 周期内各波段的亚像素坐标偏移；三层 3×3 卷积难以建模远距离自相似纹理。
2. **无监督“零空间病态性”**：基线损失 $\mathcal{L}_{\text{mosaic}} + \mathcal{L}_{\text{pan}}$ 仅约束 $1/16$ 采样波段与全波段均值梯度，高容量网络极易在未采样波段注入互相抵消的高频伪影导致验证指标崩溃（第 3 轮后即下滑）。

### 本文三大核心设计
<p align="center">
  <img src="./paper/figures/fig2_arch.png" width="95%" alt="PGCT-Net Architecture">
</p>

* **周期相位对齐 + PAN 空间打底**：在双线性基准之上构建 3 级 `Conv + PixelShuffle(2)` 残差对齐分支，并以 PAN 复制底图作为结构参考，让网络专注学习波段光谱差异。
* **PG-WCA + GDFN 轻量交互模块**：以光谱特征作为 Query、多尺度 PAN 特征金字塔作为 Key/Value，在 `8×8` 移位窗口（恰好覆盖 $2\times 2$ MSFA 周期）内实现线性复杂度的跨模态边缘检索，配合 GDFN 完成局部空谱协同过滤。
* **物理一致性 + 相位等变自监督损失**：联合 PAN 边缘自适应总变分（TV）、波段二阶差分平滑与随机旋转+非周期平移（1~7 像素）等变立方体损失，彻底消除零空间退化。

---

## 2. 定量实验与消融结果（CAVE 验证集 512×512×16）

### 2.1 全方法性能与效率对比

| 方法名称 | 训练损失 | 参数量 (M) | PSNR (dB) ↑ | SSIM ↑ | SAM (°) ↓ | ERGAS ↓ | 512×512 耗时 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Bilinear Interpolation | 无需训练 | 0.000 | 24.046 | 0.7296 | 12.302 | 6.634 | — |
| PAN-Repeat Baseline | 无需训练 | 0.000 | 30.203 | 0.9446 | 12.143 | 3.991 | — |
| Baseline-CNN (`train_demo`) | $\mathcal{L}_{\text{base}}$ | 0.033 | 34.936 | 0.9556 | 9.766 | 2.209 | 46.7 |
| ResUNet | $\mathcal{L}_{\text{full}}$ | 1.062 | 36.281 | 0.9622 | 8.537 | 1.812 | **6.9** |
| Swin-UNet (窗口空间注意力) | $\mathcal{L}_{\text{full}}$ | 0.770 | 37.488 | 0.9736 | 6.973 | 1.615 | 24.7 |
| Restormer-UNet (通道注意力) | $\mathcal{L}_{\text{full}}$ | 0.785 | 37.790 | 0.9748 | 7.107 | 1.537 | 57.0 |
| **PGCT-Net (本文，精简最优)** | $\mathcal{L}_{\text{full}}$ | **1.086** | **38.276** | **0.9762** | **6.416** | **1.455** | **27.8** |

### 2.2 损失与模块消融实验

| 实验组 | 变体配置 | PSNR (dB) ↑ | SSIM ↑ | SAM (°) ↓ | ERGAS ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **损失消融** | $\mathcal{L}_{\text{base}}$（原基线 MSE+Sobel） | 34.869 | 0.9486 | 14.054 | 2.112 |
| **损失消融** | $\mathcal{L}_{\text{phys}}$（+ L1 / 边缘 TV / 光谱平滑） | 36.196 | 0.9549 | 8.964 | 1.962 |
| **损失消融** | $\mathcal{L}_{\text{full}}$（+ 相位等变损失 $\mathcal{L}_{\text{equiv}}$） | 37.850 | 0.9749 | 7.116 | 1.544 |
| **结构消融** | w/o PhaseStem（去除相位对齐分支） | 37.904 | 0.9753 | 7.233 | 1.528 |
| **结构消融** | w/o PG-WCA（去除 PAN 引导交叉注意力） | 37.835 | 0.9755 | 6.650 | 1.525 |
| **结构消融** | + 冗余通道自注意力 (S-MSA) | 37.850 | 0.9749 | 7.116 | 1.544 |
| **结构消融** | **PGCT-Net (PhaseStem + PG-WCA + GDFN)** | **38.276** | **0.9762** | **6.416** | **1.455** |

<p align="center">
  <img src="./paper/figures/fig3_convergence.png" width="90%" alt="Convergence Curves">
</p>
<p align="center">
  <img src="./paper/figures/fig4_qualitative.png" width="90%" alt="Qualitative Results">
</p>

---

## 3. 仓库结构

```text
PGCT-Net-PAN-Transformer/
├── checkpoints/                # 预训练权重（开箱即用推理）
│   ├── pgct_net_cave.pth       # 本文最优 PGCT-Net 权重 (4.37 MB)
│   └── baseline_cnn_cave.pth   # 课程基线 CNN 权重 (0.13 MB)
├── tests/
│   └── test_smoke.py           # 单元测试（MSFA 一致性、全部网络前向与损失验证）
├── runs/                       # 全部 12 组实验的训练日志 (history.json & summary.json)
├── paper/                      # 课程论文 PDF、汇报 PPTX、汇总 JSON 及 5 组高清实验图
│   ├── PGCT_Net_Paper.pdf
│   ├── PGCT_Net_课程汇报.pptx
│   ├── all_results.json
│   └── figures/
├── dataset.py                  # CAVE 数据加载、2× 均值池化与 4×4 MSFA / PAN 退化仿真
├── models.py                   # BaselineCNN / ResUNet / Swin / Restormer / PGCT-Net
├── losses.py                   # 物理一致性与相位等变自监督损失
├── metrics.py                  # PSNR / SSIM / SAM / ERGAS 评价指标
├── train.py                    # GPU 预加载训练与评估脚本
├── infer.py                    # 预训练权重推理与定量评测脚本
├── run_all_experiments.py      # 一键复现全部对比与消融实验脚本
├── requirements.txt
└── LICENSE
```

---

## 4. 快速开始

### 4.1 安装依赖与冒烟测试（无需下载数据集）

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
python infer.py --synthetic
```

### 4.2 使用预训练权重推理与评估（需准备 CAVE 数据集）

将 CAVE 数据集 `.mat` 文件置于 `./data/CAVE/train` 与 `./data/CAVE/val` 后，即可直接加载仓库内预训练权重复现 **38.276 dB** 验证指标并导出伪彩色重建图：

```bash
python infer.py --model ssct_no_spec --ckpt ./checkpoints/pgct_net_cave.pth --data_root ./data/CAVE --save_dir ./outputs
```

### 4.3 从零训练与一键复现全套实验

```bash
# 训练 PGCT-Net（单卡 RTX 5070 Ti 约 5 分钟）
python -u train.py --exp_name pgct_net --model ssct_no_spec --loss_mode full --equiv_weight 0.6 --stride 48 --epochs 25 --batch_size 48 --lr 3e-4 --scheduler cosine --amp

# 一键复现论文中所有对比模型与消融实验
python run_all_experiments.py
```

---

## 5. 引用与致谢

本项目为《人工智能初级实践》课程设计研究与开源实现，代码仓库遵循 [MIT License](./LICENSE) 开源。
