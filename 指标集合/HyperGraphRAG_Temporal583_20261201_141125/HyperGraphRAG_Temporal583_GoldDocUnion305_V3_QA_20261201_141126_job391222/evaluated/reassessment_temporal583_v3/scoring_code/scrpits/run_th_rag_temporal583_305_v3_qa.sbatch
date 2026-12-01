#!/usr/bin/env bash
#SBATCH --job-name=thrag-v3-temporal583-qa
#SBATCH --partition=4090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --chdir=/data/user/hd53286/jx/TH-RAG
#SBATCH --output=/data/user/hd53286/jx/TH-RAG/output/thrag-v3-temporal583-qa-%j.out
#SBATCH --error=/data/user/hd53286/jx/TH-RAG/output/thrag-v3-temporal583-qa-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit this script with sbatch}"
export TZ=Asia/Shanghai
repo=/data/user/hd53286/jx/TH-RAG
export TH_RAG_OUTPUT_ROOT="$repo/output"
export TH_RAG_CORPUS_PROFILE=Temporal583-GoldDocUnion305-v3
export TH_RAG_EMBEDDING_DEVICE=cuda
export TH_RAG_EMBEDDING_BATCH_SIZE="${TH_RAG_EMBEDDING_BATCH_SIZE:-16}"
export TH_RAG_MAX_WORKERS="${TH_RAG_MAX_WORKERS:-8}"
export TH_RAG_REUSE_SHARED_GRAPH=1

shared="$TH_RAG_OUTPUT_ROOT/TH-RAG_Temporal583_GoldDocUnion305_v3_shared_graph_source_mapped"
manifest="$shared/shared_graph_manifest.json"
read -r graph_sha _ < <(sha256sum "$manifest")
start_epoch="${SLURM_JOB_START_TIME:-$(date +%s)}"
start_tag=$(date -d "@$start_epoch" +%Y%m%d_%H%M%S)
export TH_RAG_RUN_ID="TH-RAG_Temporal583_GoldDocUnion305_v3_QA_${start_tag}_job${SLURM_JOB_ID}"
run_dir="$TH_RAG_OUTPUT_ROOT/$TH_RAG_RUN_ID"
mkdir "$run_dir"
export TH_RAG_EXPECT_SHARED_MANIFEST_SHA256="$graph_sha"
export TH_RAG_NETWORK_REPORT_DIR="$run_dir/network_checks"
cp "$0" "$run_dir/submitted_script.sbatch"
cp "$manifest" "$run_dir/shared_graph_manifest_at_submission.json"
printf 'Run directory: %s\nShared graph: %s\nManifest SHA256: %s\n' "$run_dir" "$shared" "$graph_sha"
exec >"$run_dir/run.out" 2>"$run_dir/run.err"
printf 'Method: TH-RAG\nProfile: %s\nDocuments: 305\nWindows: 381\nQuestions: 583\n' "$TH_RAG_CORPUS_PROFILE"
printf 'Job ID: %s\nStarted: %s\nRun directory: %s\n' "$SLURM_JOB_ID" "$(date -d "@$start_epoch" +%Y-%m-%dT%H:%M:%S%:z)" "$run_dir"
exec bash "$repo/scrpits/run_th_rag_gpu.sbatch" full-protocol-v3
