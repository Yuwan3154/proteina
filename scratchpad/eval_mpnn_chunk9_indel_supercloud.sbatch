#!/bin/bash
#SBATCH --job-name=mpnn_indel
#SBATCH --partition=debug-gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:volta:2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --time=02:00:00
#SBATCH --output=/home/gridsan/cou/logs/%x-%j.out
#SBATCH --error=/home/gridsan/cou/logs/%x-%j.err
# Runs 2 GPU shards in parallel on 1 SuperCloud node (2x V100-32GB).
# Env vars:
#   SUITE=bad_afdb|xrun
#   OUT=/home/gridsan/cou/tri_synth_bench/mpnn_indel_eval/out
#   SEQ_MODES=raw,mpnnseq,masked (for bad_afdb) or raw,masked,mut20 (for xrun)
#   BAF_ARMS="indel:150,200,250;ladder:250" (for bad_afdb)
#   XRUN_ARMS="equal,indel" (for xrun)
#   N_SHARDS=2  SHARD_BASE=0
source /etc/profile
set -eo pipefail

SUITE=${SUITE:?SUITE must be bad_afdb or xrun}
OUT=${OUT:-/home/gridsan/cou/tri_synth_bench/mpnn_indel_eval/out}
REPO=${REPO:-/home/gridsan/cou/proteina_mpnn_indel}
TRI_CKPT=${TRI_CKPT:-/home/gridsan/cou/tri_synth_bench/mpnn_indel_eval/ckpt/s285k-EMA.ckpt}
C2C_CKPT=${C2C_CKPT:-/home/gridsan/cou/tri_synth_bench/inputs/final_twin_s29000.ckpt}
F2C_CKPT_DIR=${F2C_CKPT_DIR:-/home/gridsan/cou/Frame2ConFind/runs/f2s_v384_smoothap-pearson}
XRUN_BUNDLE=${XRUN_BUNDLE:-/home/gridsan/cou/tri_synth_bench/mpnn_indel_eval/mpnn_xrun_88_bundle.pt}
SEQ_MODES=${SEQ_MODES:-raw,mpnnseq,masked}
BAF_ARMS=${BAF_ARMS:-indel:150,200,250;ladder:250}
XRUN_ARMS=${XRUN_ARMS:-equal,indel}
N_SHARDS=${N_SHARDS:-2}
SHARD_BASE=${SHARD_BASE:-0}
K=${K:-8}

ENV_DIR=/home/gridsan/cou/cue-openfold-env
export CUE_HOST=supercloud
source "$ENV_DIR/.venv/bin/activate"
source "$ENV_DIR/activate.sh"

export TMPDIR=/home/gridsan/cou/.tmp_mpnn_indel
mkdir -p "$TMPDIR" "$OUT" /home/gridsan/cou/logs

export SIGMA_DATA=16.0
export ALIGN_W=0.3
export MLM_W=0.0
export SKIP_CONFIND_PRECOMPUTE=1
export DATA_PATH=/home/gridsan/cou/proteina/data
export MPNN_CKPT_PATH=/home/gridsan/cou/ProteinMPNN/vanilla_model_weights/v_48_020.pt
export FRAME2SEQ_HOME=/home/gridsan/cou/tri_synth_bench/pkgs/Frame2seq
export PYTHONPATH="$REPO:/home/gridsan/cou/tri_synth_bench/pkgs:/home/gridsan/cou${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=10

for f in "$TRI_CKPT" "$C2C_CKPT" "$MPNN_CKPT_PATH" "$F2C_CKPT_DIR/best.pt"; do
  [ -f "$f" ] || { echo "FATAL: missing $f"; exit 77; }
done
if [ "$SUITE" = "xrun" ]; then
  [ -f "$XRUN_BUNDLE" ] || { echo "FATAL: missing $XRUN_BUNDLE"; exit 77; }
fi

nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
git -C "$REPO" log -1 --format="[repo] $REPO HEAD %h"
echo "[run] SUITE=$SUITE SEQ_MODES=$SEQ_MODES BAF_ARMS=$BAF_ARMS XRUN_ARMS=$XRUN_ARMS SHARD_BASE=$SHARD_BASE/$N_SHARDS"

cd "$REPO"
PIDS=()
for g in 0 1; do
  SH=$((SHARD_BASE + g))
  CUDA_VISIBLE_DEVICES=$g python -u scratchpad/eval_mpnn_chunk9_indel_supercloud.py \
    --suite "$SUITE" \
    --out "$OUT" \
    --tri-ckpt "$TRI_CKPT" \
    --c2c-ckpt "$C2C_CKPT" \
    --f2c-ckpt-dir "$F2C_CKPT_DIR" \
    --xrun-bundle "$XRUN_BUNDLE" \
    --seq-modes "$SEQ_MODES" \
    --baf-arms "$BAF_ARMS" \
    --xrun-arms "$XRUN_ARMS" \
    --k "$K" \
    --shard "$SH" \
    --n-shards "$N_SHARDS" \
    > "$OUT/${SUITE}_shard${SH}.log" 2>&1 &
  PIDS+=($!)
done

rc=0
for p in "${PIDS[@]}"; do
  wait "$p" || rc=$?
done
echo "[rc] SUITE=$SUITE shards $SHARD_BASE,$((SHARD_BASE+1)) rc=$rc"
for g in 0 1; do
  echo "--- tail ${SUITE}_shard$((SHARD_BASE+g)).log ---"
  tail -n 5 "$OUT/${SUITE}_shard$((SHARD_BASE+g)).log" || true
done

if [ "$rc" -eq 0 ]; then
  python -u scratchpad/eval_mpnn_chunk9_indel_supercloud.py --suite summarize --out "$OUT" || true
fi
exit $rc
