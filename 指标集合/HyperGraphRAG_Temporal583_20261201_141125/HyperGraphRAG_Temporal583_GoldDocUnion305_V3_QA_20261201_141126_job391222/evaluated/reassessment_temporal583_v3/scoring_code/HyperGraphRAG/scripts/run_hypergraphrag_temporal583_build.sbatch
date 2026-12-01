#!/usr/bin/env bash
#SBATCH --job-name=hypergraphrag-temporal583-build
#SBATCH --partition=4090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --chdir=/data/user/hd53286/jx/HyperGraphRAG
#SBATCH --output=/data/user/hd53286/jx/HyperGraphRAG/output/hypergraphrag-temporal583-build-%j.out
#SBATCH --error=/data/user/hd53286/jx/HyperGraphRAG/output/hypergraphrag-temporal583-build-%j.err
#SBATCH --open-mode=append

# Default: real independent synthetic smoke -> reload -> FullCorpus609 graph.
# sbatch THIS_SCRIPT --smoke-only
# sbatch THIS_SCRIPT --resume /absolute/path/to/previous/build/run
# No Gold or questions are opened. This script does not run the 583-question QA.
set -euo pipefail
: "${SLURM_JOB_ID:?Submit this script with sbatch}"
TASK_ROOT=/data/user/hd53286/jx
TASK_REPO="$TASK_ROOT/HyperGraphRAG"
TASK_OUTPUT="$TASK_REPO/output"
TASK_MODE=build
TASK_RESUME=""
case "${1:-}" in
    "") [ "$#" -eq 0 ] || exit 2 ;;
    --smoke-only) [ "$#" -eq 1 ] || exit 2; TASK_MODE=smoke ;;
    --resume) [ "$#" -eq 2 ] || exit 2; TASK_RESUME="$2" ;;
    *) echo "Usage: sbatch $0 [--smoke-only | --resume ABSOLUTE_RUN_DIR]" >&2; exit 2 ;;
esac
export TZ=Asia/Shanghai
export HYPERGRAPHRAG_EMBEDDING_BATCH_SIZE="${HYPERGRAPHRAG_EMBEDDING_BATCH_SIZE:-16}"
if ! [[ "$HYPERGRAPHRAG_EMBEDDING_BATCH_SIZE" =~ ^[0-9]+$ && "$HYPERGRAPHRAG_EMBEDDING_BATCH_SIZE" =~ [1-9] ]]; then
    echo "HYPERGRAPHRAG_EMBEDDING_BATCH_SIZE must be a positive integer" >&2
    exit 2
fi
export TH_RAG_API_ENV_FILE="${TH_RAG_API_ENV_FILE:-$TASK_ROOT/api.env}"
export TH_RAG_TIMEOUT_SECONDS="${TH_RAG_TIMEOUT_SECONDS:-600}"
export LLM_TUNNEL_LOGIN="${LLM_TUNNEL_LOGIN:-hd53286@176.1.13.2}"
export LLM_TUNNEL_PORT="${LLM_TUNNEL_PORT:-0}"
case "${LOAD_SHANGWANG:-0}" in
    1)
        if ! type module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi
        module load shangwang
        ;;
    0) ;;
    *) echo "LOAD_SHANGWANG must be 0 or 1" >&2; exit 2 ;;
esac
if [ -n "$TASK_RESUME" ]; then
    [[ "$TASK_RESUME" = /* ]] || { echo "Resume requires an absolute path" >&2; exit 2; }
    TASK_RUN_DIR=$(realpath -e -- "$TASK_RESUME")
    [[ "$TASK_RUN_DIR" = "$TASK_OUTPUT/"* ]] || { echo "Resume must point inside $TASK_OUTPUT" >&2; exit 2; }
    [ -f "$TASK_RUN_DIR/build_launcher.json" ] || { echo "Missing build launcher marker" >&2; exit 2; }
else
    TASK_TAG=$(date +%Y%m%d_%H%M%S)
    TASK_RUN_DIR="$TASK_OUTPUT/HyperGraphRAG_Temporal583_FullCorpus609_Build_${TASK_TAG}_job${SLURM_JOB_ID}"
    mkdir "$TASK_RUN_DIR"
    printf '%s\n' '{"profile":"Temporal583-FullCorpus609","kind":"HyperGraphRAG_BUILD"}' > "$TASK_RUN_DIR/build_launcher.json"
fi
mkdir -p "$TASK_RUN_DIR/logs"
cp "$0" "$TASK_RUN_DIR/logs/submitted-${SLURM_JOB_ID}.sbatch"
printf 'Temporal583 build directory: %s\n' "$TASK_RUN_DIR"
printf 'Mode: %s; detailed logs: %s/logs/\n' "$TASK_MODE" "$TASK_RUN_DIR"
exec >>"$TASK_RUN_DIR/logs/build-${SLURM_JOB_ID}.out" 2>>"$TASK_RUN_DIR/logs/build-${SLURM_JOB_ID}.err"
printf 'HyperGraphRAG Temporal583 FullCorpus609; job=%s; mode=%s; run=%s\n' "$SLURM_JOB_ID" "$TASK_MODE" "$TASK_RUN_DIR"
printf 'Embedding outer_batch=%s; encoder_batch=%s; workers=1; sequential batches, no polling\n' \
    "$HYPERGRAPHRAG_EMBEDDING_BATCH_SIZE" "$HYPERGRAPHRAG_EMBEDDING_BATCH_SIZE"
# Reuse the existing independently staged CUDA environment. Its #SBATCH lines
# are ignored by bash; resource limits come from THIS submitted build script.
exec bash "$TASK_REPO/scripts/run_gpu.sbatch" \
    "$TASK_REPO/scripts/build_hypergraphrag_temporal583.py" "$TASK_MODE" --run-dir "$TASK_RUN_DIR"
