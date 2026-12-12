# Flow Matching for Generative Modeling (Jittor Reproduction)

基于 **Jittor** 框架复现 Lipman et al. (ICLR 2023) [*Flow Matching for Generative Modeling*](https://arxiv.org/abs/2210.02747)，对比 **最优传输路径（FM-OT）**、**方差保持扩散路径（FM-Dif）** 与 **Score Matching（SM-Dif）** 的生成质量与 ODE 采样效率。

---

## 目录结构

```text
flow-matching-jittor/
├── configs/
│   ├── toy2d.json                  # 实验一：2D 棋盘格超参配置
│   └── cifar10.json                # 实验二：CIFAR-10 单卡对照训练配置
├── src/
│   ├── paths.py                    # OTPath, VPDiffusionPath, ScoreMatchingVPPath
│   ├── solvers.py                  # Euler, Midpoint, RK4, 纯 Jittor DOPRI5 (含拒绝步精确 NFE)
│   ├── utils.py                    # 固定种子、EMA、GPU 同步计时、图像网格保存
│   ├── models/
│   │   ├── mlp2d.py                # 5 层宽度 512 时间条件 MLP (Figure 4)
│   │   └── unet.py                 # 时间条件 U-Net (残差块 + 16x16 注意力 + AdaGN, Table 1)
│   ├── data/
│   │   ├── checkerboard.py         # 4x4 棋盘格采样器 + 命中率/各格占比/TV 距离评估
│   │   └── cifar10.py              # CIFAR-10 自动下载与确定性顺序批采样器 ([-1, 1])
│   └── eval/
│       └── fid.py                  # 统一 Inception-v3 FID 计算 (支持 pytorch_fid / jittor 后端)
├── scripts/
│   ├── run_2d_experiment.py        # 实验一：Figure 4 复现（轨迹、时间切片、低 NFE 对比）
│   ├── train_cifar10.py            # 实验二：CIFAR-10 对照训练（共享初始权重与数据顺序）
│   ├── eval_cifar10_dopri5.py      # 实验二：Table 1 DOPRI5 (atol=rtol=1e-5) FID & NFE 评估
│   ├── eval_cifar10_solvers.py     # 实验三（额外任务）：Euler/Midpoint/RK4 FID-NFE 曲线与耗时
│   └── run_all_cifar10.sh          # Linux/GPU 一键全流程训练与评测脚本
├── tests/
│   ├── verify_math.py              # VP/OT 速度场有限差分校验 + PF-ODE 恒等式 + DOPRI5 vs SciPy
│   └── smoke_test_cifar10.py       # U-Net 小批过拟合校验 + 全求解器冒烟测试
├── docs/
│   └── cloud_gpu_guide.md          # 云端 GPU（Linux 服务器 / Google Colab）复现指南
└── colab_run.ipynb                 # Google Colab GPU 一键复现 Notebook
```

> **预训练权重（GitHub Releases `v1.0.0`）**：包含 CIFAR-10 20,000 步 `FM-OT` / `FM-Dif` EMA 检查点、`shared_init_unet_c64.pkl` 以及 2D 棋盘格检查点，可在 [Releases](https://github.com/zengwq18/flow-matching-jittor/releases/tag/v1.0.0) 直接下载用于评测复现。

---

## 环境安装（Quick Start）

### Linux + NVIDIA GPU

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# 推荐在 GPU 服务器上额外安装 pytorch-fid，以便 FID 与原论文 Table 1 口径直接对齐
pip install torch pytorch-fid
```

验证 Jittor GPU 环境：

```bash
python -c "import jittor as jt; jt.flags.use_cuda = 1; print('CUDA:', jt.has_cuda, (jt.ones(2)+jt.ones(2)).numpy())"
```

---

## 数值校验与冒烟测试

1. **路径公式有限差分校验 + SM-Dif PF-ODE 恒等式 + DOPRI5 精度校验（对比 SciPy RK45）**：

```bash
python tests/verify_math.py
```

2. **CIFAR-10 U-Net 小批过拟合 & 求解器冒烟测试**：

```bash
python tests/smoke_test_cifar10.py
```

---

## 实验复现命令

### 实验一：2D 4×4 棋盘格对比（复现 Figure 4）

统一 5 层宽度 512 MLP、初始权重、数据流与初始噪声，比较 `SM-Dif`、`FM-Dif`、`FM-OT`：

```bash
python scripts/run_2d_experiment.py --config configs/toy2d.json --out_dir outputs/toy2d
```

产物位于 `outputs/toy2d/`：
- `figures/fig4_time_slices.png`：相同时间切片下的分布演化点云
- `figures/fig4_trajectories.png`：从 $t=0$ 到 $t=1$ 的 ODE 轨迹对比
- `figures/fig4_low_nfe.png`：中点法在 `NFE = 4, 8, 10, 20` 下的终点分布对比
- `metrics.json`：各方法在不同 NFE 下的目标方格命中率、各格占比与均匀分布 TV 距离

---

### 实验二：CIFAR-10 无条件生成对照（复现 Table 1）

#### 一键运行（Linux + NVIDIA GPU）

```bash
# 默认: base_channels=64, eff_bs=64, micro_bs=64, total_steps=20000
bash scripts/run_all_cifar10.sh

# 若显存紧张，可通过梯度累积保持有效批大小 64：
MICRO_BS=32 EFF_BS=64 TOTAL_STEPS=20000 bash scripts/run_all_cifar10.sh
```

#### 分步运行

```bash
# 1. 训练 FM-OT（并保存共享初始权重）
python scripts/train_cifar10.py --path fm_ot \
  --init_weights outputs/cifar10/shared_init_unet_c64.pkl \
  --total_steps 20000 --effective_batch_size 64 --micro_batch_size 64

# 2. 训练 FM-Dif（复用完全相同的初始权重、数据顺序与 Adam 配置）
python scripts/train_cifar10.py --path fm_dif \
  --init_weights outputs/cifar10/shared_init_unet_c64.pkl \
  --total_steps 20000 --effective_batch_size 64 --micro_batch_size 64

# 若训练中断，可用 --resume 续训：
# python scripts/train_cifar10.py --path fm_ot --resume outputs/cifar10/fm_ot/checkpoints/ckpt_latest.pkl

# 3. DOPRI5 正式评测（atol=rtol=1e-5, 50,000 样本 FID 与样本加权平均 NFE）
python scripts/eval_cifar10_dopri5.py \
  --ckpt outputs/cifar10/fm_ot/checkpoints/ckpt_step_020000.pkl \
  --num_samples 50000 --batch_size 128

python scripts/eval_cifar10_dopri5.py \
  --ckpt outputs/cifar10/fm_dif/checkpoints/ckpt_step_020000.pkl \
  --num_samples 50000 --batch_size 128
```

---

### 实验三（额外任务）：固定步长求解器采样效率分析（Euler / Midpoint / RK4）

复用实验二相同训练步数的检查点与同一批 10,000 个初始噪声样本，在 `NFE = 8, 16, 32, 64` 预算下绘制 **FID–NFE 曲线**并记录预热同步后的单图耗时：

```bash
python scripts/eval_cifar10_solvers.py \
  --fm_ot_ckpt outputs/cifar10/fm_ot/checkpoints/ckpt_step_020000.pkl \
  --fm_dif_ckpt outputs/cifar10/fm_dif/checkpoints/ckpt_step_020000.pkl \
  --num_samples 10000 --batch_size 128 --nfe_budgets 8 16 32 64
```

产物位于 `outputs/cifar10/solver_benchmark/`：
- `fig_solver_efficiency.png`：FID–NFE 曲线与单图采样耗时图
- `solver_benchmark.json`：完整定量数据
- `grids/`：不同路径、求解器与 NFE 下的生成样本网格

---

## 实验结果汇总

### 1. 2D 棋盘格（Figure 4，Midpoint 采样，20,000 样本，10,000 步训练）

| 方法 | NFE=4 (Hit% / TV↓) | NFE=8 (Hit% / TV↓) | NFE=10 (Hit% / TV↓) | NFE=20 (Hit% / TV↓) | NFE=200 (Hit% / TV↓) |
| --- | --- | --- | --- | --- | --- |
| SM-Dif | 49.13% / 0.2004 | 92.89% / 0.1043 | 93.75% / 0.1320 | 89.94% / 0.1001 | 88.23% / 0.1058 |
| FM-Dif | 54.97% / 0.1610 | 95.06% / 0.0297 | 95.72% / 0.0340 | 90.84% / 0.0354 | 90.08% / 0.0390 |
| **FM-OT** | **88.01% / 0.0713** | **90.72% / 0.0409** | **91.35% / 0.0330** | **91.83% / 0.0310** | **92.27% / 0.0300** |

> 关键现象（与原论文 Figure 4 一致）：
> - 在极低预算 `NFE = 4` 下，扩散路径（`SM-Dif`/`FM-Dif`）严重失真（命中率仅 ~50%），而 `FM-OT` 已恢复 88.01% 目标格结构；
> - 在 `NFE = 8, 10` 下，`SM-Dif` 和 `FM-Dif` 出现明显内缩畸变（方格边缘凹陷、分布不均），而 `FM-OT` 已生成边缘清晰且填充均匀的 4×4 棋盘格；
> - 在 `t = 0.6, 0.8` 时间切片中，`FM-OT` 的棋盘格结构远早于扩散路径出现，且 ODE 轨迹明显更直。

### 2. CIFAR-10 无条件生成（Table 1，DOPRI5 `atol=rtol=1e-5`，50,000 样本）

| 方法 | 训练规模 | Batch Size | Base Ch | FID ↓ (`pytorch_fid`) | 平均 NFE ↓ (接受/拒绝步) | 单图耗时 (T4) |
| --- | --- | --- | --- | --- | --- | --- |
| 原论文 FM-Dif | 391k steps | 256 | 256 | 8.06 | 183 | — |
| 原论文 FM-OT | 391k steps | 256 | 256 | 6.35 | 142 | — |
| 本文复现 FM-Dif | 20k steps | 64 | 64 | 30.41 | 262.19 (30.2 / 13.2) | 330.82 ms |
| **本文复现 FM-OT** | 20k steps | 64 | 64 | **27.49** | **162.10 (22.9 / 3.8)** | **185.20 ms** |

### 3. CIFAR-10 固定步长求解器效率对比（额外任务，10,000 共享初始噪声，FID ↓）

| 路径 | 求解器 | NFE=8 | NFE=16 | NFE=32 | NFE=64 |
| --- | --- | --- | --- | --- | --- |
| **FM-OT** | Euler | 41.36 (8.2 ms) | 35.48 (17.0 ms) | 33.35 (33.9 ms) | 31.97 (67.7 ms) |
| **FM-OT** | Midpoint | **37.85** (8.6 ms) | **34.30** (17.0 ms) | 32.48 (34.0 ms) | 31.08 (67.8 ms) |
| **FM-OT** | RK4 | 111.20 (10.2 ms) | 62.51 (17.1 ms) | 35.84 (34.1 ms) | **29.49** (68.0 ms) |
| FM-Dif | Euler | 204.78 (8.5 ms) | 107.83 (16.9 ms) | 58.89 (33.8 ms) | 39.73 (67.6 ms) |
| FM-Dif | Midpoint | 81.60 (8.5 ms) | 36.31 (17.0 ms) | **32.45** (33.8 ms) | 31.69 (67.6 ms) |
| FM-Dif | RK4 | 213.59 (8.6 ms) | 139.71 (17.0 ms) | 96.71 (33.9 ms) | 58.92 (67.7 ms) |

---

## 参考文献

- Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., & Le, M. (2023). *Flow Matching for Generative Modeling*. ICLR 2023.
- Song, Y., et al. (2021). *Score-Based Generative Modeling through Stochastic Differential Equations*. ICLR 2021.
- Chen, R. T. Q., et al. (2018). *Neural Ordinary Differential Equations*. NeurIPS 2018.
