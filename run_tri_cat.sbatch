#!/bin/bash
#SBATCH --job-name=tri_cat
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --output=/orcd/scratch/orcd/011/chenxiou/proteina_t2cat/logs/%x-%j.out
#SBATCH --error=/orcd/scratch/orcd/011/chenxiou/proteina_t2cat/logs/%x-%j.err
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@60
#
# T2 CAT-topology regime (user 2026-10-27/29: CATH 30 % / TED 70 % draw per CAT, Engaging H200). Clone of run_tri_t8.sbatch with the CAT store
# + reference index (CAT_STORE_DIR) instead of the T8 pack/index and the T8 split. Partition / account / QOS / --gres / --time are given at submit; the GPU TYPE
# IS PINNED for the run (successors re-request this job's TresPerNode). BATCH and ACCUM are REQUIRED env and must give NGPU x BATCH x ACCUM = 32
# (user D4). torchrun + --ntasks-per-node 1 (repo DDP pattern). The loader needs the store on node-reachable fast storage (so3/002) and
# launches ranks as separate processes (fork workers share the RAM index).
source /etc/profile >/dev/null 2>&1 || true
set -uo pipefail
trap 'echo "[$(date)] SIGUSR1 received; waiting for SIGTERM."' USR1
# Duplicate submissions of one run on different partitions (user 2026-11-22): the first job to start claims the run; it cancels its
# siblings only after the preflight checks and the run lock (commit point below), and releases the claim if it dies before that.
# The claim file keeps the owner id so a --requeue of the owner passes. Every successor is queued the same way (user 2026-12-14), each
# segment with its own sibling file, so each segment has its own claim.
if [ -n "${SIBLING_FILE:-}" ]; then
    CLAIM="$SIBLING_FILE.claim"
    if ( set -C; echo "$SLURM_JOB_ID" > "$CLAIM" ) 2>/dev/null; then
        :
    elif [ -e "$CLAIM" ]; then
        [ "$(cat "$CLAIM")" = "$SLURM_JOB_ID" ] || { echo "run already claimed by job '$(cat "$CLAIM")'; exiting"; exit 0; }
    else
        echo "FATAL: cannot create claim $CLAIM"; exit 83
    fi
    # a requeued claimant that already committed keeps the claim on any exit: releasing it would let a leftover copy claim and fork the chain
    [ -e "$SIBLING_FILE.committed" ] || trap 'rm -f "$CLAIM"' EXIT
fi

REPO="${REPO:-/orcd/scratch/orcd/011/chenxiou/proteina_t2cat}"
ENV_DIR="${ENV_DIR:-/home/chenxiou/cue-openfold-env-sm120}"
export DATA_PATH=/orcd/pool/006/chenxiou/proteina/data
# cat_store_fo = the store rebuilt with file-order CATH segment boundaries (user 2026-12-09); the old cat_store truncated ~560 members
export CAT_STORE_DIR="${CAT_STORE_DIR:-/orcd/compute/so3/002/chenxi/t2_cat/cat_store_fo}"
export USALIGN_BIN="${USALIGN_BIN:-/home/chenxiou/.local/bin/USalign}"
# 0.3 / 0.3 from the 1500-step sweep (user 2026-09-10, job 22483230); T8 keeps the recipe (Q10)
export ALIGN_W="${ALIGN_W:-0.3}"
export MLM_W="${MLM_W:-0.3}"
CONFIG="${CONFIG:-training_contact_tri_cat_confind_v1}"
RUN="${RUN:-tri_cat_confind_v1}"
BATCH="${BATCH:?BATCH (per-GPU batch, from measured memory) is required}"
ACCUM="${ACCUM:?ACCUM (gradient accumulation) is required}"
[ -f "$CAT_STORE_DIR/cat_pair_index.pt" ] && [ -f "$CAT_STORE_DIR/members.tsv" ] && [ -f "$CAT_STORE_DIR/entries.tsv" ] || { echo "FATAL: no CAT store under $CAT_STORE_DIR"; exit 76; }
[ -x "$USALIGN_BIN" ] || { echo "FATAL: USalign binary $USALIGN_BIN is not executable"; exit 77; }

export TMPDIR=/tmp/chenxiou_${SLURM_JOB_ID:-nojob}
mkdir -p "$REPO/logs" "$TMPDIR"
[ ${#TMPDIR} -le 70 ] || { echo "FATAL: TMPDIR ${#TMPDIR} chars > 70: $TMPDIR"; exit 78; }

cd "$REPO" || exit 3
echo "[$(date)] host=$(hostname) jobid=${SLURM_JOB_ID:-?} batch=$BATCH accum=$ACCUM config=$CONFIG run=$RUN store=$CAT_STORE_DIR"
git log --oneline -1

[[ $BATCH =~ ^[1-9][0-9]*$ && $ACCUM =~ ^[1-9][0-9]*$ ]] || { echo "FATAL: BATCH='$BATCH' ACCUM='$ACCUM' must be positive integers"; exit 81; }

unset GPU_CHECKED  # never inherited: an exported value would skip the checks and leave GPU_CC unset
gpu_checks() {
    GPU_CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | tr -d ' ' | sort -u)
    [ -n "$GPU_CC" ] && [ "$(echo "$GPU_CC" | wc -l)" -eq 1 ] || { echo "FATAL: need exactly one GPU arch, got: '$GPU_CC'"; exit 79; }
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | sort -u)
    [ "$(echo "$GPU_NAME" | wc -l)" -eq 1 ] || { echo "FATAL: mixed GPU models: $GPU_NAME"; exit 79; }
    NGPU=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
    [ "$NGPU" -eq "${SLURM_GPUS_ON_NODE:-$NGPU}" ] || { echo "FATAL: nvidia-smi sees $NGPU GPUs, SLURM granted ${SLURM_GPUS_ON_NODE}"; exit 80; }
    [ $((NGPU * BATCH * ACCUM)) -eq 32 ] || { echo "FATAL: $NGPU x $BATCH x $ACCUM != 32 (effective batch, user D4)"; exit 81; }
    echo "[$(date)] gpu=$GPU_NAME x$NGPU (sm $GPU_CC)"
    GPU_CHECKED=1
}
# a segment with sibling copies: GPU checks before the commit point, so a bad allocation exits with the copies still queued (user 2026-12-10)
[ -n "${SIBLING_FILE:-}" ] && gpu_checks

# one live segment per run name (same lock as the CB-8 launcher: a LIVE holder state, never "squeue printed something")
LOCK=/orcd/scratch/orcd/011/chenxiou/c2c_store/.run.lock.${SLURM_JOB_NAME}
if ! mkdir "$LOCK" 2>/dev/null; then
    HOLDER=$(cat "$LOCK/jobid" 2>/dev/null)
    if [ "$HOLDER" != "$SLURM_JOB_ID" ]; then
        # a job slurmctld has purged makes squeue exit 1 with "Invalid job id" (measured 2026-10-14): that is GONE, not a
        # failed query; any other failure still refuses to judge
        ST=""; RC=0; ERR=""
        if [ -n "$HOLDER" ]; then
            # ONE call: state, error text and exit code from the same query
            ST=$(squeue -h -j "$HOLDER" -o %T 2>"$TMPDIR/lock_sq.err"); RC=$?; ERR=$(cat "$TMPDIR/lock_sq.err")
            if [ "$RC" -ne 0 ] && printf '%s' "$ERR" | grep -q "Invalid job id"; then ST=""; RC=0; fi
        fi
        [ "$RC" -eq 0 ] || { echo "[lock] squeue failed (rc=$RC: $ERR); refusing to judge whether $HOLDER is alive. Exiting."; exit 0; }
        # take the lock only from a holder that cannot be training: gone, PENDING (requeued after a SIGKILL'd segment
        # that never ran its EXIT trap) or terminal; any other state (RUNNING, SIGNALING, REQUEUED, ...) may have ranks
        case "$ST" in
            ""|PENDING|COMPLETED|FAILED|CANCELLED|TIMEOUT|PREEMPTED|NODE_FAIL|OUT_OF_MEMORY|BOOT_FAIL|DEADLINE)
                echo "[lock] stale lock from $HOLDER (state '${ST:-gone}'); taking it." ;;
            *)
                echo "[lock] job $HOLDER is $ST and may hold the run; this duplicate exits cleanly."; exit 0 ;;
        esac
    fi
fi
mkdir -p "$LOCK"
echo "$SLURM_JOB_ID" > "$LOCK/jobid"
LOCK_PID=$BASHPID
trap '[ "$BASHPID" = "$LOCK_PID" ] && rm -rf "$LOCK"' EXIT
if [ -n "${SIBLING_FILE:-}" ]; then
    # commit point: the EXIT trap above replaced the claim-release trap, so the claim now stays for good
    echo "$SLURM_JOB_ID" > "$SIBLING_FILE.committed" || echo "[$(date)] WARNING: could not write $SIBLING_FILE.committed"
    for j in $(cat "$SIBLING_FILE"); do
        [ "$j" = "$SLURM_JOB_ID" ] && continue
        scancel "$j" || { rc=$?; echo "[$(date)] WARNING: scancel $j failed (rc $rc); if it starts it exits 'already claimed'"; }
    done
    unset SIBLING_FILE
fi
echo "[lock] held by $SLURM_JOB_ID on $(hostname)"

# the GPU type stays pinned for the whole run (user 2026-10-14): every segment, not only chaining ones, needs a typed gres
for TRY in 1 2 3; do  # 3 tries 30 s apart (user 2026-12-09): a slurmctld timeout once returned nothing (A/B 31882441)
    JOBINFO=$(scontrol show job "$SLURM_JOB_ID" | tr ' ' '\n')
    CHAIN_GRES=$(printf '%s\n' "$JOBINFO" | sed -n 's|^TresPerNode=gres/||p')
    CHAIN_TIME=$(printf '%s\n' "$JOBINFO" | sed -n 's|^TimeLimit=||p')
    case "$CHAIN_GRES" in gpu:*:*) [ -n "$CHAIN_TIME" ] && break;; esac
    [ "$TRY" -lt 3 ] && { echo "[$(date)] scontrol show job gave gres '$CHAIN_GRES' time '$CHAIN_TIME' (try $TRY of 3); retrying in 30 s"; sleep 30; }
done
case "$CHAIN_GRES" in gpu:*:*) ;; *) echo "FATAL: gres '$CHAIN_GRES' has no GPU type; the type must stay pinned"; exit 82;; esac
[ -n "$CHAIN_TIME" ] || { echo "FATAL: no TimeLimit from scontrol show job"; exit 82; }
# a BATCH / ACCUM that does not fit the requested GPUs is a setup error every successor would repeat: stop before queueing one (user 2026-12-10)
REQ_GPU=${CHAIN_GRES##*:}
[[ $REQ_GPU =~ ^[1-9][0-9]*$ ]] && [ $((REQ_GPU * BATCH * ACCUM)) -eq 32 ] || { echo "FATAL: requested $REQ_GPU x $BATCH x $ACCUM != 32 (gres $CHAIN_GRES)"; exit 81; }

# full segment length + floor (user 2026-12-13): with --time-min Slurm may shorten a segment to fit before a maintenance window, so
# successors re-request SEG_TIME (default: this job's TimeLimit, as before) and SEG_TIME_MIN instead of inheriting a shortened limit
SEG_TIME="${SEG_TIME:-$CHAIN_TIME}"
SEG_TIME_MIN="${SEG_TIME_MIN:-}"
CHAIN="${CHAIN:-0}"
CHAIN_MARK="$REPO/.chain_submitted.${SLURM_JOB_ID:-none}"
if [ "$CHAIN" -gt 0 ] && [ -e "$CHAIN_MARK" ]; then
    echo "[$(date)] successor already queued for job $SLURM_JOB_ID (requeue detected); not queueing another"
    CHAIN=0
fi
if [ "$CHAIN" -gt 0 ]; then
    # one copy per GPU partition (user 2026-12-14), the account / QOS each first-segment copy used; the first to start claims the run
    NEXT_SIB="$REPO/logs/${SLURM_JOB_NAME}.siblings.${SLURM_JOB_ID}"
    QUEUED=""; REFUSED=""
    for TRIPLE in "mit_normal_gpu mit_amf_advanced_gpu mit_amf_advanced_gpu" "mit_preemptable mit_general normal" "pi_so3 mit_general normal"; do
        read -r P A Q <<< "$TRIPLE"
        NEW=$(CHAIN=$((CHAIN - 1)) CONFIG="$CONFIG" RUN="$RUN" BATCH="$BATCH" ACCUM="$ACCUM" REPO="$REPO" OVERRIDES="${OVERRIDES:-}" \
              ENV_DIR="$ENV_DIR" CAT_STORE_DIR="$CAT_STORE_DIR" USALIGN_BIN="$USALIGN_BIN" ALIGN_W="$ALIGN_W" MLM_W="$MLM_W" \
              SEG_TIME="$SEG_TIME" SEG_TIME_MIN="$SEG_TIME_MIN" SIBLING_FILE="$NEXT_SIB" \
              sbatch --parsable --dependency=afterany:${SLURM_JOB_ID} --partition="$P" --account="$A" --qos="$Q" \
                     --gres="$CHAIN_GRES" --cpus-per-task="${SLURM_CPUS_PER_TASK:-16}" --mem="${SLURM_MEM_PER_NODE}M" --time="$SEG_TIME" ${SEG_TIME_MIN:+--time-min="$SEG_TIME_MIN"} \
                     --job-name="$SLURM_JOB_NAME" "$REPO/run_tri_cat.sbatch")
        NEW=${NEW%%;*}
        if [[ $NEW =~ ^[0-9]+$ ]]; then
            # appended, never overwritten: ids from a retry after a requeue are cancelled at the claimant's commit point too
            echo "$NEW" >> "$NEXT_SIB"
            QUEUED="$QUEUED $NEW"
            echo "Submitted batch job $NEW"
            echo "[$(date)] queued next chain segment on $P ($A / $Q) $CHAIN_GRES $SEG_TIME (min ${SEG_TIME_MIN:-none}) (CHAIN=$((CHAIN - 1)) remaining)"
        else
            REFUSED="$REFUSED $P"
        fi
    done
    # >= 1 copy queued: keep them and mark (user 2026-12-14); none: no mark, so a requeue of this job retries all three
    [ -n "$QUEUED" ] && touch "$CHAIN_MARK"
    [ -n "$REFUSED" ] && echo "[$(date)] WARNING: sbatch refused the successor copy on:$REFUSED (queued:${QUEUED:- none}; siblings $NEXT_SIB)"
    [ -n "$QUEUED" ] || echo "[$(date)] WARNING: NO successor queued; the chain ends with this segment unless it is requeued"
fi

# a segment without sibling copies checks its GPUs only after queueing the next one (user 2026-12-09): a bad allocation (Slurm granted 1 of 2 GPUs, 12-08) used to end the chain
[ -n "${GPU_CHECKED:-}" ] || gpu_checks
export CUE_HOST=engaging TORCH_CUDA_ARCH_LIST="$GPU_CC"
source "$ENV_DIR/.venv/bin/activate"
source "$ENV_DIR/activate.sh"

export SKIP_CONFIND_PRECOMPUTE=1 DATALOADER_TIMEOUT_S=1800
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
# ⛔ compile caches on /orcd/compute/so3/002, never scratch (user 2026-10-11: tens of thousands of files filled the
# scratch file quota); per arch, since compiled kernels are arch-specific; GPU_CC, not CC: activate.sh exports CC=gcc
CACHE=/orcd/compute/so3/002/chenxi/t8_compile_cache/sm${GPU_CC/./}
export TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor TRITON_CACHE_DIR=$CACHE/triton
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=$REPO${PYTHONPATH:+:$PYTHONPATH}

# not exec'd: the EXIT trap must still release the lock; OVERRIDES unquoted on purpose (space-separated hydra pairs)
torchrun --standalone --nproc_per_node="$NGPU" proteinfoundation/train.py \
    --config_name "$CONFIG" --ngpus_per_node "$NGPU" --nnodes 1 \
    run_name_="$RUN" +opt.batch_size="$BATCH" opt.accumulate_grad_batches="$ACCUM" \
    ${OVERRIDES:-}
rc=$?
echo "CAT_EXIT=$rc"
exit $rc
