#!/bin/bash
#SBATCH --job-name=d36s4_post
#SBATCH -p xeon-p8
#SBATCH -c 4
#SBATCH --time=4-04:00:00
#SBATCH --output=/home/gridsan/cou/logs/d36s4_post-%j.out
# W17: artifact guard + per-target sample times for one d36_s4_ours.sbatch job (submit with --dependency=afterany).
# PIDFILE = the job's protein ids (one per line), JOBLOG = that job's .out log (the pipeline logs to stdout;
# for a non-array job pass the glob d36s4_ours-<jobid>_*.out, the extractor expands globs),
# OUTP = output prefix; writes ${OUTP}_check.csv and ${OUTP}_sample_times.csv.
set -o pipefail
source /etc/profile
module load conda/Python-ML-2025b-pytorch
source activate cathfold
SMOKE=${SMOKE:-0}
NSAMP=${NSAMP:-1024}
PIDFILE=${PIDFILE:?}; JOBLOG=${JOBLOG:?}; OUTP=${OUTP:?}; EVAL=${EVAL:?}
C0=ca_dssp_extlig_no-sin-pos-emb_beta-1p3-2_finetune-all_v1p6_default-fold-sum_2-seq-S25_16-eff-bs_200-epoch_pdb_purge-test_warmup_maxlen-256_cutoff-190828_unified
case "$SMOKE" in
  0) C=${C0}_v3 ;;
  1) C=${C0}_c8smoke2; [ "$NSAMP" = 8 ] || { echo "SMOKE=1 needs NSAMP=8"; exit 2; } ;;
  *) echo "SMOKE must be 0 or 1"; exit 2 ;;
esac
IB=/home/gridsan/cou/proteina/inference/$C/seq_cond_segment
cd /home/gridsan/cou/proteina
python scripts/d36/w17_s4_check.py --ib "$IB" --nsamp "$NSAMP" --out "${OUTP}_check.csv" $(cat "$PIDFILE")
rc=$?
python scripts/d36/extract_sample_times.py --logs "$JOBLOG" --eval_csv "$EVAL" --out "${OUTP}_sample_times.csv"
rc2=$?
echo "W17_S4_POST check_rc=$rc times_rc=$rc2 times_rows=$(($(wc -l < "${OUTP}_sample_times.csv") - 1)) END=$(date)"
[ "$rc" -eq 0 ] && rc=$rc2
exit $rc
