#!/usr/bin/env bash
#SBATCH --job-name=hypergraphrag-temporal583-continue
#SBATCH --partition=4090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --chdir=/data/user/hd53286/jx/HyperGraphRAG
#SBATCH --output=/data/user/hd53286/jx/HyperGraphRAG/output/hypergraphrag-temporal583-continue-%j.out
#SBATCH --error=/data/user/hd53286/jx/HyperGraphRAG/output/hypergraphrag-temporal583-continue-%j.err
#SBATCH --open-mode=append

# Re-submit this same script after interruption; the five-retry budget persists.
# sbatch THIS_SCRIPT [ABSOLUTE_GRAPH_BUNDLE]
set -euo pipefail
: "${SLURM_JOB_ID:?Submit this script with sbatch}"
TASK_ROOT=/data/user/hd53286/jx
TASK_REPO="$TASK_ROOT/HyperGraphRAG"
if [ "$#" -gt 1 ]; then echo "Usage: sbatch $0 [ABSOLUTE_GRAPH_BUNDLE]" >&2; exit 2; fi
TASK_BUNDLE="${1:-$TASK_REPO/output/HyperGraphRAG_Temporal583_FullCorpus609_Graph}"
[[ "$TASK_BUNDLE" = /* ]] || { echo "Graph bundle must be an absolute path" >&2; exit 2; }
TASK_BUNDLE=$(realpath -e -- "$TASK_BUNDLE")
[ -f "$TASK_BUNDLE/bundle.json" ] || { echo "Missing exported graph bundle" >&2; exit 2; }
export TZ=Asia/Shanghai
export HYPERGRAPHRAG_EMBEDDING_BATCH_SIZE=16
export TH_RAG_API_ENV_FILE="${TH_RAG_API_ENV_FILE:-$TASK_ROOT/api.env}"
export TH_RAG_TIMEOUT_SECONDS="${TH_RAG_TIMEOUT_SECONDS:-600}"
export LLM_TUNNEL_LOGIN="${LLM_TUNNEL_LOGIN:-hd53286@176.1.13.2}"
export LLM_TUNNEL_PORT="${LLM_TUNNEL_PORT:-0}"
case "${LOAD_SHANGWANG:-0}" in
    1)
        if ! type module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi
        module load shangwang ;;
    0) ;;
    *) echo "LOAD_SHANGWANG must be 0 or 1" >&2; exit 2 ;;
esac
TASK_LOGS="$TASK_BUNDLE/logs/continue-${SLURM_JOB_ID}"
mkdir -p "$TASK_LOGS"
cp "$0" "$TASK_LOGS/submitted.sbatch"
printf 'Temporal583 continuation logs: %s\nShared graph: %s/index\n' "$TASK_LOGS" "$TASK_BUNDLE"
exec >>"$TASK_LOGS/continue-${SLURM_JOB_ID}.out" 2>>"$TASK_LOGS/continue-${SLURM_JOB_ID}.err"
printf 'HTTP concurrency=1; old-failure retries=5; embedding batch=16; interval=3s; 429 backoff=60..600s\n'
exec bash "$TASK_REPO/scripts/run_gpu.sbatch" \
    "$TASK_REPO/scripts/continue_hypergraphrag_temporal583.py" run \
    --bundle "$TASK_BUNDLE" --max-retries 5 --min-interval 3 --backoff-base 60 --backoff-cap 600
