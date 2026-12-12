#!/usr/bin/env bash
# End-to-end CIFAR-10 training & evaluation pipeline for Linux + NVIDIA GPU.
# Ensures FM-OT and FM-Dif share identical initial weights, data order, and hyperparameters.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON="${PYTHON:-python3}"
DATA_DIR="${DATA_DIR:-./data/cifar10}"
OUT_ROOT="${OUT_ROOT:-./outputs/cifar10}"
TOTAL_STEPS="${TOTAL_STEPS:-20000}"
EFF_BS="${EFF_BS:-64}"
MICRO_BS="${MICRO_BS:-64}"
BASE_CH="${BASE_CH:-64}"
EVAL_SAMPLES="${EVAL_SAMPLES:-50000}"
SOLVER_SAMPLES="${SOLVER_SAMPLES:-10000}"
EVAL_BS="${EVAL_BS:-128}"
FID_BACKEND="${FID_BACKEND:-auto}"

INIT_W="${OUT_ROOT}/shared_init_unet_c${BASE_CH}.pkl"

echo "=== [1/4] Training FM-OT (${TOTAL_STEPS} steps, eff_bs=${EFF_BS}, micro_bs=${MICRO_BS}) ==="
$PYTHON scripts/train_cifar10.py \
  --path fm_ot \
  --data_dir "$DATA_DIR" \
  --out_dir "${OUT_ROOT}/fm_ot" \
  --total_steps "$TOTAL_STEPS" \
  --effective_batch_size "$EFF_BS" \
  --micro_batch_size "$MICRO_BS" \
  --base_channels "$BASE_CH" \
  --init_weights "$INIT_W" \
  --use_cuda true

echo "=== [2/4] Training FM-Dif (${TOTAL_STEPS} steps, exact same init weights & data order) ==="
$PYTHON scripts/train_cifar10.py \
  --path fm_dif \
  --data_dir "$DATA_DIR" \
  --out_dir "${OUT_ROOT}/fm_dif" \
  --total_steps "$TOTAL_STEPS" \
  --effective_batch_size "$EFF_BS" \
  --micro_batch_size "$MICRO_BS" \
  --base_channels "$BASE_CH" \
  --init_weights "$INIT_W" \
  --use_cuda true

echo "=== [3/4] Table 1 Eval: DOPRI5 (atol=rtol=1e-5, N=${EVAL_SAMPLES}) ==="
$PYTHON scripts/eval_cifar10_dopri5.py \
  --ckpt "${OUT_ROOT}/fm_ot/checkpoints/ckpt_step_$(printf '%06d' "$TOTAL_STEPS").pkl" \
  --data_dir "$DATA_DIR" \
  --num_samples "$EVAL_SAMPLES" \
  --batch_size "$EVAL_BS" \
  --fid_backend "$FID_BACKEND" \
  --use_cuda true

$PYTHON scripts/eval_cifar10_dopri5.py \
  --ckpt "${OUT_ROOT}/fm_dif/checkpoints/ckpt_step_$(printf '%06d' "$TOTAL_STEPS").pkl" \
  --data_dir "$DATA_DIR" \
  --num_samples "$EVAL_SAMPLES" \
  --batch_size "$EVAL_BS" \
  --fid_backend "$FID_BACKEND" \
  --use_cuda true

echo "=== [4/4] Extra Task: Fixed-step Solvers (Euler/Midpoint/RK4, NFE=8,16,32,64, N=${SOLVER_SAMPLES}) ==="
$PYTHON scripts/eval_cifar10_solvers.py \
  --fm_ot_ckpt "${OUT_ROOT}/fm_ot/checkpoints/ckpt_step_$(printf '%06d' "$TOTAL_STEPS").pkl" \
  --fm_dif_ckpt "${OUT_ROOT}/fm_dif/checkpoints/ckpt_step_$(printf '%06d' "$TOTAL_STEPS").pkl" \
  --data_dir "$DATA_DIR" \
  --out_dir "${OUT_ROOT}/solver_benchmark" \
  --num_samples "$SOLVER_SAMPLES" \
  --batch_size "$EVAL_BS" \
  --nfe_budgets 8 16 32 64 \
  --fid_backend "$FID_BACKEND" \
  --use_cuda true

echo "=== All CIFAR-10 experiments completed! Outputs in ${OUT_ROOT} ==="
