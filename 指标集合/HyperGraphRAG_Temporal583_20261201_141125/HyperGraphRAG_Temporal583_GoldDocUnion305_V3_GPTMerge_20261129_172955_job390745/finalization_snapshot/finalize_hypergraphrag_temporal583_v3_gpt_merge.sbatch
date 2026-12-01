#!/usr/bin/env bash
#SBATCH --job-name=HyperGraphRAG-Temporal583-305V3-finalize
#SBATCH --partition=4090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --chdir=/data/user/hd53286/jx/HyperGraphRAG
#SBATCH --output=/data/user/hd53286/jx/HyperGraphRAG/output/HyperGraphRAG_Temporal583_GoldDocUnion305_V3_Finalize_job%j.bootstrap.out
#SBATCH --error=/data/user/hd53286/jx/HyperGraphRAG/output/HyperGraphRAG_Temporal583_GoldDocUnion305_V3_Finalize_job%j.bootstrap.err
#SBATCH --open-mode=append
set -euo pipefail
: "${SLURM_JOB_ID:?Submit with sbatch}"
if [ "$#" -ne 2 ]; then
    echo "Usage: sbatch $0 /partial-V3-source-run /GPT-merged-run" >&2; exit 2
fi
TASK_ROOT=/data/user/hd53286/jx
TASK_REPO="$TASK_ROOT/HyperGraphRAG"
TASK_SOURCE=$(realpath -e -- "$1")
TASK_TARGET=$(realpath -e -- "$2")
[[ "$TASK_SOURCE" = "$TASK_REPO/output/HyperGraphRAG_Temporal583_GoldDocUnion305_V3_Build_"* ]] || exit 2
[[ "$TASK_TARGET" = "$TASK_REPO/output/HyperGraphRAG_Temporal583_GoldDocUnion305_V3_GPTMerge_"* ]] || exit 2
export TZ=Asia/Shanghai HYPERGRAPHRAG_EMBEDDING_BATCH_SIZE=4
TASK_TAG=$(date +%Y%m%d_%H%M%S)
TASK_PREFIX="HyperGraphRAG_Temporal583_GoldDocUnion305_V3_Finalize_${TASK_TAG}_job${SLURM_JOB_ID}"
TASK_RUN="$TASK_REPO/output/$TASK_PREFIX"
mkdir "$TASK_RUN"
printf '%s\n' '{"profile":"Temporal583-GoldDocUnion305-v3","kind":"HyperGraphRAG_V3_GPT_MERGE_FINALIZE"}' > "$TASK_RUN/launcher.json"
mkdir -p "$TASK_RUN/logs"
for TASK_EXT in out err; do
    TASK_BOOTSTRAP="$TASK_REPO/output/HyperGraphRAG_Temporal583_GoldDocUnion305_V3_Finalize_job${SLURM_JOB_ID}.bootstrap.$TASK_EXT"
    if [ -f "$TASK_BOOTSTRAP" ]; then mv -- "$TASK_BOOTSTRAP" "$TASK_RUN/logs/${TASK_PREFIX}_slurm.$TASK_EXT"; fi
done
cp -- "$0" "$TASK_RUN/logs/${TASK_PREFIX}_submitted.sbatch"
printf 'V3 source run: %s\nGPT merge run: %s\nFinalize log run: %s\n' "$TASK_SOURCE" "$TASK_TARGET" "$TASK_RUN"
exec >>"$TASK_RUN/logs/$TASK_PREFIX.out" 2>>"$TASK_RUN/logs/$TASK_PREFIX.err"
ln -sfn -- "logs/$TASK_PREFIX.out" "$TASK_RUN/run.out"
ln -sfn -- "logs/$TASK_PREFIX.err" "$TASK_RUN/run.err"
printf 'Offline scope check, new-process GPU reload, and publish only. No API request or QA.\n'
exec bash "$TASK_REPO/scripts/run_gpu.sbatch" \
    "$TASK_REPO/scripts/gpt_merge_hypergraphrag_temporal583_v3.py" \
    finalize --source-run "$TASK_SOURCE" --run-dir "$TASK_TARGET"
