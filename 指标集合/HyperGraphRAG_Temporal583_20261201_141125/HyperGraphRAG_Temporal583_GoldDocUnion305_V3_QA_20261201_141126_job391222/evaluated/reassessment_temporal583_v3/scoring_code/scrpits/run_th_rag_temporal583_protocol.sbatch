#!/usr/bin/env bash
#SBATCH --job-name=th-rag-temporal583-protocol
#SBATCH --partition=4090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --chdir=/data/user/hd53286/jx/TH-RAG
#SBATCH --output=/data/user/hd53286/jx/TH-RAG/output/th-rag-temporal583-protocol-%j.out
#SBATCH --error=/data/user/hd53286/jx/TH-RAG/output/th-rag-temporal583-protocol-%j.err
#SBATCH --open-mode=append

# Submit:
#   sbatch /data/user/hd53286/jx/TH-RAG/scrpits/run_th_rag_temporal583_protocol.sbatch
# Reuse the complete shared graph/index and rerun retrieval + Answer for ALL 583 queries.
# Final report: output/<run_id>/evaluated/reassessment_v1/protocol_report.md
# Rules: thrag_reassessment_protocol_zh.txt. Unlabeled/unobservable metrics stay NA.
set -euo pipefail
if [ "$#" -ne 0 ]; then
    echo "Usage: sbatch $0" >&2
    exit 2
fi
: "${SLURM_JOB_ID:?Submit this script with sbatch}"
export TZ=Asia/Shanghai
TASK_REPO=/data/user/hd53286/jx/TH-RAG
export TH_RAG_OUTPUT_ROOT="$TASK_REPO/output"
export TH_RAG_REUSE_SHARED_GRAPH=1
# Pin the now-complete 1533/1533 shared graph manifest. This run never rebuilds it.
export TH_RAG_EXPECT_SHARED_MANIFEST_SHA256="${TH_RAG_EXPECT_SHARED_MANIFEST_SHA256:-12bdbfd8e1125c1a8857a87dec37d4bd50c44d5a60f30e2e60d0b9d7f4382a91}"
TASK_SHARED_MANIFEST="$TH_RAG_OUTPUT_ROOT/TH-RAG_Temporal583_shared_graph/shared_graph_manifest.json"
read -r TASK_SHARED_SHA _ < <(sha256sum "$TASK_SHARED_MANIFEST")
if [ "$TASK_SHARED_SHA" != "$TH_RAG_EXPECT_SHARED_MANIFEST_SHA256" ]; then
    echo "Shared graph manifest changed; expected $TH_RAG_EXPECT_SHARED_MANIFEST_SHA256, observed $TASK_SHARED_SHA" >&2
    exit 1
fi
export TH_RAG_EMBEDDING_BATCH_SIZE="${TH_RAG_EMBEDDING_BATCH_SIZE:-16}"
export TH_RAG_MAX_WORKERS="${TH_RAG_MAX_WORKERS:-8}"
TASK_START_EPOCH="${SLURM_JOB_START_TIME:-$(date +%s)}"
TASK_START_TAG=$(date -d "@$TASK_START_EPOCH" +%Y%m%d_%H%M%S)
TASK_START_TIME=$(date -d "@$TASK_START_EPOCH" +%Y-%m-%dT%H:%M:%S%:z)
export TH_RAG_RUN_ID="TH-RAG_Temporal583_Protocol_${TASK_START_TAG}_job${SLURM_JOB_ID}"
TASK_RUN_DIR="$TH_RAG_OUTPUT_ROOT/$TH_RAG_RUN_ID"
mkdir "$TASK_RUN_DIR"
export TH_RAG_NETWORK_REPORT_DIR="$TASK_RUN_DIR/network_checks"
cp "$0" "$TASK_RUN_DIR/submitted_script.sbatch"
cp "$TASK_SHARED_MANIFEST" "$TASK_RUN_DIR/shared_graph_manifest_at_submission.json"
printf 'Run directory: %s\nFinal report: %s/evaluated/reassessment_v1/protocol_report.md\n' "$TASK_RUN_DIR" "$TASK_RUN_DIR"
exec >"$TASK_RUN_DIR/run.out" 2>"$TASK_RUN_DIR/run.err"
printf 'Method: TH-RAG\nDataset: Temporal583 (609 documents, 583 questions)\n'
printf 'Job ID: %s\nStarted at: %s\nRun directory: %s\n' "$SLURM_JOB_ID" "$TASK_START_TIME" "$TASK_RUN_DIR"
printf 'Shared graph: %s\nShared manifest SHA256: %s\n' "$TASK_SHARED_MANIFEST" "$TASK_SHARED_SHA"
printf 'Embedding batch size: %s; workers: %s\n' "$TH_RAG_EMBEDDING_BATCH_SIZE" "$TH_RAG_MAX_WORKERS"
# Reuse the original CUDA environment staging, api.env, SSH SOCKS tunnel and logs.
exec bash "$TASK_REPO/scrpits/run_th_rag_gpu.sbatch" full-protocol
