#!/usr/bin/env bash
#SBATCH --job-name=graphrag-formal583
#SBATCH --array=0-30%1
#SBATCH --partition=4090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --chdir=/data/user/hd53286/jx
#SBATCH --output=/data/user/hd53286/jx/experiments/graphrag/v3/logs/qa-%A_%a.out
#SBATCH --error=/data/user/hd53286/jx/experiments/graphrag/v3/logs/qa-%A_%a.err
set -euo pipefail
task_root=/data/user/hd53286/jx
task_stage=$(mktemp -d "/tmp/graphrag-api-${SLURM_JOB_ID}-XXXXXX")
trap 'rm -rf -- "$task_stage"' EXIT
cp "$task_root/.cache/archives/graphrag-gpu-env.tar" "$task_root/.cache/archives/graphrag-gpu-env.tar.sha256" "$task_stage/"
(
 cd "$task_stage"
 sha256sum -c graphrag-gpu-env.tar.sha256
 tar -xf graphrag-gpu-env.tar
 rm graphrag-gpu-env.tar
 tar -xf "$task_root/.cache/graphrag-v3-runtime-source.tar"
)
export PYTHONPATH="$task_stage/GraphRAG:$task_root/experiments/graphrag/src:$task_root"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 LITELLM_LOCAL_MODEL_COST_MAP=True
export GRAPHRAG_EMBEDDING_DEVICE=cuda CUBLAS_WORKSPACE_CONFIG=:4096:8 GRAPHRAG_CPU_THREADS="$SLURM_CPUS_PER_TASK"
export TIKTOKEN_CACHE_DIR="$task_root/.cache/tiktoken"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
task_python="$task_stage/graphrag-gpu/bin/python"
if [[ "$SLURM_ARRAY_TASK_ID" == 0 ]]; then
 task_method=GraphRAG-L
 task_shard=0
else
 task_method=GraphRAG-G
 task_shard=$((SLURM_ARRAY_TASK_ID-1))
fi
"$task_python" -u "$task_root/experiments/graphrag/scripts/qa_support/tunnel.py" \
 --python "$task_python" --method "$task_method" --shard "$task_shard" \
 --log "$task_root/experiments/graphrag/v3/logs/qa-ssh-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err"
