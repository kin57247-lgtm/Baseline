#!/usr/bin/env bash
#SBATCH --job-name=HyperGraphRAG-Temporal583-305V3-build
#SBATCH --partition=4090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --chdir=/data/user/hd53286/jx/HyperGraphRAG
#SBATCH --output=/data/user/hd53286/jx/HyperGraphRAG/output/HyperGraphRAG_Temporal583_GoldDocUnion305_V3_Build_job%j.bootstrap.out
#SBATCH --error=/data/user/hd53286/jx/HyperGraphRAG/output/HyperGraphRAG_Temporal583_GoldDocUnion305_V3_Build_job%j.bootstrap.err
#SBATCH --open-mode=append
set -euo pipefail
: "${SLURM_JOB_ID:?Submit with sbatch}"
TASK_REPO=/data/user/hd53286/jx/HyperGraphRAG
export TZ=Asia/Shanghai
# Fixed windows are longer than historical1200-token chunks; FP32 batch4 keeps
# CUDA memory bounded. V3 explicitly permits smaller recorded batches.
export HYPERGRAPHRAG_EMBEDDING_BATCH_SIZE=4
export TH_RAG_API_ENV_FILE=/data/user/hd53286/jx/api.env
export TH_RAG_TIMEOUT_SECONDS=600
export LLM_TUNNEL_LOGIN="${LLM_TUNNEL_LOGIN:-hd53286@176.1.13.2}"
export LLM_TUNNEL_PORT="${LLM_TUNNEL_PORT:-0}"
TASK_TAG=$(date +%Y%m%d_%H%M%S)
TASK_PREFIX="HyperGraphRAG_Temporal583_GoldDocUnion305_V3_Build_${TASK_TAG}_job${SLURM_JOB_ID}"
if [ "$#" -eq 0 ]; then
    TASK_RUN="$TASK_REPO/output/$TASK_PREFIX"
    mkdir "$TASK_RUN"
    printf '%s\n' '{"profile":"Temporal583-GoldDocUnion305-v3","kind":"HyperGraphRAG_V3_BUILD"}' > "$TASK_RUN/launcher.json"
elif [ "$#" -eq 2 ] && [ "$1" = --resume ]; then
    TASK_RUN=$(realpath -e -- "$2")
    [[ "$TASK_RUN" = "$TASK_REPO/output/HyperGraphRAG_Temporal583_GoldDocUnion305_V3_Build_"* ]] || exit 2
else
    echo "Usage: sbatch $0 [--resume ABSOLUTE_RUN_DIR]" >&2; exit 2
fi
mkdir -p "$TASK_RUN/logs"
printf 'V3 build directory: %s\n' "$TASK_RUN"
for TASK_EXT in out err; do
    TASK_BOOTSTRAP="$TASK_REPO/output/HyperGraphRAG_Temporal583_GoldDocUnion305_V3_Build_job${SLURM_JOB_ID}.bootstrap.$TASK_EXT"
    if [ -f "$TASK_BOOTSTRAP" ]; then mv -- "$TASK_BOOTSTRAP" "$TASK_RUN/logs/${TASK_PREFIX}_slurm.$TASK_EXT"; fi
done
cp -- "$0" "$TASK_RUN/logs/${TASK_PREFIX}_submitted.sbatch"
exec >>"$TASK_RUN/logs/$TASK_PREFIX.out" 2>>"$TASK_RUN/logs/$TASK_PREFIX.err"
ln -sfn -- "logs/$TASK_PREFIX.out" "$TASK_RUN/run.out"
ln -sfn -- "logs/$TASK_PREFIX.err" "$TASK_RUN/run.err"
printf 'V3:305 docs/381 fixed body windows; Flash only; HTTP1; automatic retries0; GPU FP32 batch4\n'
exec bash "$TASK_REPO/scripts/run_gpu.sbatch" \
    "$TASK_REPO/scripts/build_hypergraphrag_temporal583_v3.py" build --run-dir "$TASK_RUN"
