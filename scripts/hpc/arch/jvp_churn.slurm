#!/bin/bash
#SBATCH --job-name=jvp_churn
#SBATCH --partition=ampere
#SBATCH --account=GIROLAMI-SL2-GPU
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=logs/arch/%x_%j.log
#
# Covariance-shaped (single-JVP) churn on CoBit-S LM1B (configs/lm1b/continuous/eval/jvp_churn_sweep.py).
# Submit through scripts/site/submit.sh. "/" separates list items (sbatch --export splits on commas).
#
#   PHASE=probe  held-out Jacobian probe (scripts/jvp_churn/jacobian_probe.py), carry null and noisier
#                [PROBE_N=512] [PROBE_EVERY=4] [PROBE_NFE=64] [PROBE_GAMMA=0.2]
#   PHASE=gen    generation + GenPPL + unigram entropy, one run_eval per arm, paired by EVAL_SEED
#                ARMS="base/jvp:0.5/diag:0.5"  CELLS="64:0.2" for the JVP/diag arms
#                BASE_CELLS (default CELLS) for the base arm, e.g. the gamma front "64:0.05/64:0.1/..."
#                [JC_SIGMA_LO JC_SIGMA_HI JC_RATIO_MAX] [EVAL_SEED=42] [DGC_NUM_SAMPLES] (smoke only)
set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-/rds/user/rg625/hpc-work/BitstreamDiffusion}"
source "$PROJECT_DIR/scripts/hpc/guidance/env.sh"
cd "$PROJECT_DIR"
: "${PHASE:?}"
export EVAL_SEED="${EVAL_SEED:-42}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True" TOKENIZERS_PARALLELISM=false
CONFIG=configs/lm1b/continuous/eval/jvp_churn_sweep.py
mkdir -p logs/arch results/jvp_churn
echo "[jvp] commit $(git rev-parse --short HEAD) | python $($COBIT_PYTHON -V 2>&1) | PHASE=$PHASE"
nvidia-smi -i 0 --query-gpu=name,memory.total --format=csv,noheader

if [ "$PHASE" = probe ]; then
  for carry in null noisier; do
    t0=$(date +%s)
    "$COBIT_PYTHON" scripts/jvp_churn/jacobian_probe.py --config "$CONFIG" \
      --data results/dgc/gamma_euler/data/lm1b_test_bits.pt \
      --out "results/jvp_churn/probe_lm1b_nfe${PROBE_NFE:-64}_g${PROBE_GAMMA:-0.2}_${carry}" \
      --n_seq "${PROBE_N:-512}" --every "${PROBE_EVERY:-4}" --nfe "${PROBE_NFE:-64}" --gamma "${PROBE_GAMMA:-0.2}" \
      --carry "$carry" --check_fd
    echo "[jvp] probe carry=$carry seconds: $(( $(date +%s) - t0 ))"
  done
elif [ "$PHASE" = gen ]; then
  : "${ARMS:?}" "${CELLS:?}"
  for arm in ${ARMS//\// }; do
    kind="${arm%%:*}"
    if [ "$kind" = base ]; then
      export JC_KIND=base CELLS_RUN="${BASE_CELLS:-$CELLS}"
    else
      export JC_KIND="$kind" JC_ALPHA="${arm#*:}" CELLS_RUN="$CELLS"
    fi
    echo "[jvp] arm=$arm cells=$CELLS_RUN seed=$EVAL_SEED"
    t0=$(date +%s)
    CELLS="$CELLS_RUN" "$COBIT_PYTHON" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=1 \
      -m evaluation.run_eval --config "$CONFIG" --metrics external_ppl
    CELLS="$CELLS_RUN" "$COBIT_PYTHON" -m evaluation.compute_entropy_from_caches --config "$CONFIG"
    echo "[jvp] arm=$arm generation+GenPPL+entropy seconds: $(( $(date +%s) - t0 ))"
  done
else
  echo "[jvp] unknown PHASE=$PHASE"; exit 1
fi
echo "[jvp] finished $(date)"
