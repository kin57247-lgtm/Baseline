#!/usr/bin/env bash
#SBATCH --job-name=th-rag-gpu-tunnel
#SBATCH --partition=4090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --chdir=/data/user/hd53286/jx/TH-RAG
#SBATCH --output=/data/user/hd53286/jx/preparation/logs/th-rag-gpu-%j.out
#SBATCH --error=/data/user/hd53286/jx/preparation/logs/th-rag-gpu-%j.err

set -euo pipefail
export TH_RAG_EMBEDDING_DEVICE=cuda
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export LLM_TUNNEL_LOGIN="${LLM_TUNNEL_LOGIN:-hd53286@176.1.13.2}"
export LLM_TUNNEL_PORT="${LLM_TUNNEL_PORT:-0}"
export LOAD_SHANGWANG="${LOAD_SHANGWANG:-0}"
export TH_RAG_RUN_ID="${TH_RAG_RUN_ID:-temporal583-gpu-main}"
export TH_RAG_MAX_WORKERS="${TH_RAG_MAX_WORKERS:-8}"
# Keep the CUDA_VISIBLE_DEVICES assigned by Slurm.
# Default remains network-only; pilot explicitly enables model API requests.
exec /data/user/hd53286/jx/TH-RAG/scrpits/run_th_rag.sh "${@}"
