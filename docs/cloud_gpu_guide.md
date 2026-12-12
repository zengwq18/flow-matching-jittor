# 云端 GPU 训练与评测指南（Linux 服务器 / Google Colab）

本指南提供两种通用的 GPU 复现方式，涵盖 CIFAR-10 无条件生成对照训练（Table 1）与固定步长 ODE 求解器效率评测。

---

## 方案 A：Linux + NVIDIA GPU 云算力服务器

适用于任意带 NVIDIA GPU（建议显存 ≥ 16 GB）的 Linux 服务器或云算力实例。

### 1. 克隆仓库并安装依赖

```bash
git clone https://github.com/zengwq18/flow-matching-jittor.git
cd flow-matching-jittor

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# 推荐安装 torch 与 pytorch-fid，使 FID 与原论文 Table 1 的 Inception-v3 口径对齐
pip install torch pytorch-fid
```

### 2. 验证 CUDA 与项目自检

```bash
python -c "import jittor as jt; jt.flags.use_cuda = 1; print('CUDA:', jt.has_cuda, (jt.ones(2)+jt.ones(2)).numpy())"
python tests/verify_math.py
python tests/smoke_test_cifar10.py
```

### 3. 启动全流程（推荐在 `tmux` 中后台运行）

```bash
tmux new -s fm

# 一键完成：FM-OT 训练 -> FM-Dif 训练 -> DOPRI5 50k FID/NFE -> Euler/Midpoint/RK4 10k 评测
TOTAL_STEPS=20000 EFF_BS=64 MICRO_BS=64 BASE_CH=64 bash scripts/run_all_cifar10.sh
```

> **调参提示**：
> - 若显存更充裕，可同比例提高模型宽度或训练步数（例如 `BASE_CH=128 TOTAL_STEPS=50000 EFF_BS=128 MICRO_BS=128`），确保 FM-OT 与 FM-Dif 使用完全一致的预算；
> - 若显存紧张，可通过减小 `MICRO_BS` 自动启用梯度累积（如 `MICRO_BS=32 EFF_BS=64`），保持有效批大小不变。

### 4. 汇总实验指标表

```bash
python scripts/generate_report_tables.py
```

---

## 方案 B：Google Colab GPU

### 方式 1：直接使用一键 Notebook（推荐）

在 Google Colab 中打开仓库根目录下的 [`colab_run.ipynb`](../colab_run.ipynb)，选择 GPU 运行时（T4 / L4 / A100 等）并依次执行全部单元即可完成：
- 自动克隆仓库到本地高速盘 `/content/flow-matching-jittor`；
- 自动适配 Colab 环境并安装 Jittor + CUDA 兼容工具包；
- 支持可选挂载 Google Drive（默认备份至 `MyDrive/flow-matching-jittor-outputs`）实现断点续训与结果持久化；
- 自动运行完整训练、DOPRI5 50k 评测、固定步长求解器对比及图表可视化。

### 方式 2：Colab 环境兼容说明（Python 3.13 / CUDA 13）

若 Colab 默认运行时升级至 Python 3.13 + CUDA 13 + `g++ 13`，直接 `pip install jittor` 可能触发 `numpy<2.0` 源码编译或 `nvcc` 头文件兼容报错。推荐按以下方式在独立 Python 3.11 环境中编译运行（`colab_run.ipynb` 已内置自动化实现）：

```bash
apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq g++-12
uv venv --python 3.11 --seed /content/.venv
uv pip install --python /content/.venv/bin/python \
  'numpy>=1.24,<2.0' 'scipy>=1.11' 'matplotlib>=3.8' 'pillow>=10.0' 'tqdm>=4.65' \
  torch torchvision pytorch-fid 'jittor>=1.3.10'

# 拉取 Jittor 官方兼容 CUDA 12.2 + cuDNN 8，并使用 g++-12 编译
/content/.venv/bin/python -m jittor_utils.install_cuda
cc_path=/usr/bin/g++-12 /content/.venv/bin/python -c \
  "import jittor as jt; jt.flags.use_cuda=1; print('CUDA:', jt.has_cuda)"
```

---

## 断点续训说明

训练默认定期保存 `checkpoints/ckpt_latest.pkl`（包含模型权重、EMA 权重、训练步数与损失历史），若运行中断，只需附加 `--resume` 即可严格对齐原始数据流无缝续训：

```bash
python scripts/train_cifar10.py --path fm_ot \
  --resume outputs/cifar10/fm_ot/checkpoints/ckpt_latest.pkl \
  --total_steps 20000 --use_cuda true
```
