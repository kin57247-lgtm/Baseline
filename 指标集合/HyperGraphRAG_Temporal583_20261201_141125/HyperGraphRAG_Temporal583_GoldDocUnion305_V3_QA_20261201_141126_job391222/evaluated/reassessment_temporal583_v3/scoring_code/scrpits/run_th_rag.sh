#!/usr/bin/env bash
set -euo pipefail

TASK_REPO=/data/user/hd53286/jx/TH-RAG
TASK_ROOT=/data/user/hd53286/jx
TASK_MODE="${1:-preflight}"
if [ "$#" -gt 1 ]; then
    echo "Usage: $0 [preflight|pilot|build|build-305-v3|build-305-v3-gpt-00247|recover-build|continue-build|continue-build-14|continue-build-10-gpt|index|answer|evaluate|full|full-protocol|full-protocol-v3]" >&2
    exit 2
fi
case "$TASK_MODE" in
    preflight|pilot|build|build-305-v3|build-305-v3-gpt-00247|recover-build|continue-build|continue-build-14|continue-build-10-gpt|index|answer|evaluate|full|full-protocol|full-protocol-v3) ;;
    *) echo "Unknown stage: $TASK_MODE" >&2; exit 2 ;;
esac
if [ "$TASK_MODE" != preflight ] && [ -z "${SLURM_JOB_ID:-}" ]; then
    echo "Submit experiment stages through sbatch scrpits/run_th_rag_gpu.sbatch STAGE." >&2
    exit 2
fi

export TH_RAG_API_ENV_FILE="${TH_RAG_API_ENV_FILE:-$TASK_ROOT/api.env}"
export TH_RAG_RUN_ID="${TH_RAG_RUN_ID:-temporal583-main}"
export TH_RAG_MAX_WORKERS="${TH_RAG_MAX_WORKERS:-8}"
export TH_RAG_EMBEDDING_DEVICE="${TH_RAG_EMBEDDING_DEVICE:-cuda}"
case "$TH_RAG_EMBEDDING_DEVICE" in
    cuda) TASK_ENV_PROFILE=gpu ;;
    cpu) TASK_ENV_PROFILE=cpu; export CUDA_VISIBLE_DEVICES="" ;;
    *) echo "TH_RAG_EMBEDDING_DEVICE must be cuda or cpu." >&2; exit 2 ;;
esac
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export TIKTOKEN_CACHE_DIR="$TASK_ROOT/.cache/tiktoken"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS" OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"

TASK_TMP_BASE="${SLURM_TMPDIR:-/tmp}"
[ -d "$TASK_TMP_BASE" ] || TASK_TMP_BASE=/tmp
TASK_STAGE_DIR=$(mktemp -d "$TASK_TMP_BASE/th-rag-tunnel-${SLURM_JOB_ID:-manual}-XXXXXX")
TASK_SSH_PID=""
TASK_CHILD_PID=""
cleanup() {
    local task_status=$?
    if [ -n "$TASK_CHILD_PID" ]; then
        kill "$TASK_CHILD_PID" 2>/dev/null || true
        wait "$TASK_CHILD_PID" 2>/dev/null || true
    fi
    if [ -n "$TASK_SSH_PID" ]; then
        kill "$TASK_SSH_PID" 2>/dev/null || true
        wait "$TASK_SSH_PID" 2>/dev/null || true
    fi
    rm -rf -- "$TASK_STAGE_DIR"
    if [ "$TASK_MODE" = full ] || [ "$TASK_MODE" = full-protocol ] || [ "$TASK_MODE" = full-protocol-v3 ]; then
        local elapsed=$SECONDS
        printf '[job] Total elapsed=%02d:%02d:%02d exit_code=%d\n' \
            "$((elapsed / 3600))" "$((elapsed / 60 % 60))" "$((elapsed % 60))" "$task_status"
    fi
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

TASK_PYTHON="$TASK_ROOT/envs/th-rag-$TASK_ENV_PROFILE/bin/python"
case "${TH_RAG_STAGE_ENV:-1}" in
    1)
        TASK_ARCHIVE="$TASK_ROOT/.cache/archives/th-rag-$TASK_ENV_PROFILE-env.tar"
        echo "Preparing $TASK_ENV_PROFILE environment on the compute node."
        cp "$TASK_ARCHIVE" "$TASK_ARCHIVE.sha256" "$TASK_STAGE_DIR/"
        (
            cd "$TASK_STAGE_DIR"
            sha256sum -c "th-rag-$TASK_ENV_PROFILE-env.tar.sha256"
            tar -xf "th-rag-$TASK_ENV_PROFILE-env.tar"
            rm "th-rag-$TASK_ENV_PROFILE-env.tar"
        )
        export TH_RAG_ENV_ARCHIVE_SHA256
        TH_RAG_ENV_ARCHIVE_SHA256=$(awk '{print $1}' "$TASK_STAGE_DIR/th-rag-$TASK_ENV_PROFILE-env.tar.sha256")
        export TH_RAG_CANONICAL_ENV="$TASK_ROOT/envs/th-rag-$TASK_ENV_PROFILE"
        export TH_RAG_STAGE_PREFIX="$TASK_STAGE_DIR/th-rag-$TASK_ENV_PROFILE"
        TASK_PYTHON="$TH_RAG_STAGE_PREFIX/bin/python"
        ;;
    0) ;;
    *) echo "TH_RAG_STAGE_ENV must be 0 or 1." >&2; exit 2 ;;
esac

cd "$TASK_REPO"
if [ "$TASK_ENV_PROFILE" = gpu ]; then
    "$TASK_PYTHON" - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit('CUDA unavailable; submit run_th_rag_gpu.sbatch to partition 4090 with one GPU')
print(f'GPU environment: torch={torch.__version__}, CUDA={torch.version.cuda}, device={torch.cuda.get_device_name(0)}', flush=True)
PY
fi
if [ "$TASK_MODE" = pilot ]; then
    export TH_RAG_MAX_WORKERS=1
    "$TASK_PYTHON" "$TASK_REPO/scrpits/run_th_rag_pilot.py" --check
fi
TASK_CHECK_TAG="${SLURM_JOB_ID:-manual-$(date +%Y%m%dT%H%M%S)-$$}"
TASK_NETWORK_DIR="${TH_RAG_NETWORK_REPORT_DIR:-${TH_RAG_OUTPUT_ROOT:-$TASK_REPO/results}/network_checks/$TASK_CHECK_TAG}"
mkdir -p "$TASK_NETWORK_DIR"
TASK_REPORT="$TASK_NETWORK_DIR/preflight.json"
TASK_SSH_LOG="$TASK_NETWORK_DIR/ssh.stderr"
echo "Stage: $TASK_MODE; node: $(hostname)"
echo "Network report: $TASK_REPORT"

# Validate credentials and capacity before a paid stage can dispatch anything.
TASK_PREFLIGHT_ROLE=()
if [ "$TASK_MODE" = recover-build ] || [ "$TASK_MODE" = continue-build ] || [ "$TASK_MODE" = continue-build-14 ] || [ "$TASK_MODE" = build-305-v3 ]; then
    TASK_PREFLIGHT_ROLE=(--role build)
elif [ "$TASK_MODE" = continue-build-10-gpt ] || [ "$TASK_MODE" = build-305-v3-gpt-00247 ]; then
    TASK_PREFLIGHT_ROLE=(--role online)
elif { [ "$TASK_MODE" = full ] && [ "${TH_RAG_REUSE_SHARED_GRAPH:-0}" = 1 ]; } || [ "$TASK_MODE" = full-protocol ] || [ "$TASK_MODE" = full-protocol-v3 ]; then
    TASK_PREFLIGHT_ROLE=(--role online)
fi
case "$TASK_MODE" in
    recover-build|continue-build|continue-build-14|build-305-v3)
        "$TASK_PYTHON" "$TASK_REPO/scrpits/preflight_tunnel.py" --check-config build
        ;;
    continue-build-10-gpt|build-305-v3-gpt-00247)
        "$TASK_PYTHON" "$TASK_REPO/scrpits/preflight_tunnel.py" --check-config answer
        ;;
    full)
        TASK_CONFIG_STAGE=full
        if [ "${TH_RAG_REUSE_SHARED_GRAPH:-0}" = 1 ]; then TASK_CONFIG_STAGE=answer; fi
        "$TASK_PYTHON" "$TASK_REPO/scrpits/preflight_tunnel.py" --check-config "$TASK_CONFIG_STAGE"
        ;;
    full-protocol)
        "$TASK_PYTHON" "$TASK_REPO/scrpits/preflight_tunnel.py" --check-config answer
        ;;
    full-protocol-v3)
        "$TASK_PYTHON" "$TASK_REPO/scrpits/preflight_tunnel.py" --check-config answer
        ;;
    build|answer)
        "$TASK_PYTHON" "$TASK_REPO/scrpits/preflight_tunnel.py" --check-config "$TASK_MODE"
        ;;
esac

case "$TASK_MODE" in
    preflight|pilot|build|build-305-v3|build-305-v3-gpt-00247|recover-build|continue-build|continue-build-14|continue-build-10-gpt|answer|full|full-protocol|full-protocol-v3)
        LLM_TUNNEL_LOGIN="${LLM_TUNNEL_LOGIN:-hd53286@176.1.13.2}"
        LLM_TUNNEL_PORT="${LLM_TUNNEL_PORT:-0}"
        if [ -z "${LLM_TUNNEL_IDENTITY:-}" ] && [ -f /data/user/hd53286/.ssh/th_rag_tunnel_ed25519 ]; then
            LLM_TUNNEL_IDENTITY=/data/user/hd53286/.ssh/th_rag_tunnel_ed25519
        fi
        if [[ ! "$LLM_TUNNEL_LOGIN" =~ ^([a-zA-Z0-9_.-]+@)?[a-zA-Z0-9_.-]+$ ]]; then
            echo "LLM_TUNNEL_LOGIN must be a login host or user@host." >&2
            exit 2
        fi
        case "${LOAD_SHANGWANG:-0}" in
            1)
                if ! type module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi
                module load shangwang
                ;;
            0) ;;
            *) echo "LOAD_SHANGWANG must be 0 or 1." >&2; exit 2 ;;
        esac
        command -v ssh >/dev/null
        # Port 0 selects a free local port. SSH detects any intervening collision.
        LLM_TUNNEL_PORT=$("$TASK_PYTHON" - "$LLM_TUNNEL_PORT" <<'PY'
import socket, sys
value = sys.argv[1]
if not value.isascii() or not value.isdigit() or not 0 <= int(value) <= 65535:
    raise SystemExit("LLM_TUNNEL_PORT must be an integer between 0 and 65535")
with socket.socket() as sock:
    sock.bind(("127.0.0.1", int(value)))
    print(sock.getsockname()[1])
PY
        )
        TASK_SSH_OPTIONS=(
            -NT -o BatchMode=yes -o NumberOfPasswordPrompts=0
            -o ExitOnForwardFailure=yes -o ConnectTimeout=10 -o ConnectionAttempts=1
            -o ServerAliveInterval=30 -o ServerAliveCountMax=3
            -o StrictHostKeyChecking=yes -o ForwardAgent=no
            -D "127.0.0.1:$LLM_TUNNEL_PORT"
        )
        if [ -n "${LLM_TUNNEL_IDENTITY:-}" ]; then
            TASK_SSH_OPTIONS+=(-i "$LLM_TUNNEL_IDENTITY" -o IdentitiesOnly=yes)
        fi
        if [ "${LLM_TUNNEL_VERBOSE:-0}" = 1 ]; then TASK_SSH_OPTIONS+=(-v); fi
        echo "Starting SSH SOCKS tunnel via $LLM_TUNNEL_LOGIN on 127.0.0.1:$LLM_TUNNEL_PORT"
        ssh "${TASK_SSH_OPTIONS[@]}" "$LLM_TUNNEL_LOGIN" 2>"$TASK_SSH_LOG" &
        TASK_SSH_PID=$!
        TASK_TUNNEL_READY=0
        for ((TASK_ATTEMPT=0; TASK_ATTEMPT<150; TASK_ATTEMPT++)); do
            if ! kill -0 "$TASK_SSH_PID" 2>/dev/null; then break; fi
            if "$TASK_PYTHON" - "$LLM_TUNNEL_PORT" <<'PY'
import socket, sys
try:
    with socket.create_connection(("127.0.0.1", int(sys.argv[1])), timeout=0.3) as sock:
        sock.settimeout(0.5)
        sock.sendall(b"\x05\x01\x00")
        raise SystemExit(0 if sock.recv(2) == b"\x05\x00" else 1)
except OSError:
    raise SystemExit(1)
PY
            then
                if kill -0 "$TASK_SSH_PID" 2>/dev/null; then TASK_TUNNEL_READY=1; fi
                break
            fi
            sleep 0.2
        done
        if [ "$TASK_TUNNEL_READY" != 1 ]; then
            "$TASK_PYTHON" "$TASK_REPO/scrpits/preflight_tunnel.py" \
                --output "$TASK_REPORT" --startup-error SSH_TUNNEL_START_FAILED || true
            echo "SSH tunnel failed. Check $TASK_SSH_LOG (authentication, host key or forwarding permission)." >&2
            exit 1
        fi
        export TH_RAG_PROXY_URL="socks5h://127.0.0.1:$LLM_TUNNEL_PORT"
        "$TASK_PYTHON" "$TASK_REPO/scrpits/preflight_tunnel.py" --output "$TASK_REPORT" "${TASK_PREFLIGHT_ROLE[@]}"
        ;;
esac

run_python() {
    "$TASK_PYTHON" "$@" &
    TASK_CHILD_PID=$!
    local task_status=0
    wait "$TASK_CHILD_PID" || task_status=$?
    TASK_CHILD_PID=""
    return "$task_status"
}
run_pipeline() {
    run_python "$TASK_REPO/pipeline.py" --dataset temporal583 --steps "$@"
}
case "$TASK_MODE" in
    preflight) echo "Network-only check complete; no authentication headers or model calls sent." ;;
    pilot)
        "$TASK_PYTHON" "$TASK_REPO/scrpits/run_th_rag_pilot.py" &
        TASK_CHILD_PID=$!
        TASK_PILOT_STATUS=0
        wait "$TASK_CHILD_PID" || TASK_PILOT_STATUS=$?
        TASK_CHILD_PID=""
        exit "$TASK_PILOT_STATUS"
        ;;
    build) run_pipeline graph_build ;;
    build-305-v3) run_python "$TASK_REPO/scrpits/build_th_rag_temporal583_305_v3.py" build ;;
    build-305-v3-gpt-00247) run_python "$TASK_REPO/scrpits/build_th_rag_temporal583_305_v3_gpt_00247_v2.py" ;;
    recover-build) run_python "$TASK_REPO/scrpits/recover_th_rag_temporal583.py" recover ;;
    continue-build) run_python "$TASK_REPO/scrpits/continue_th_rag_temporal583.py" continue ;;
    continue-build-14) run_python "$TASK_REPO/scrpits/continue_th_rag_temporal583_14_chunks.py" ;;
    continue-build-10-gpt) run_python "$TASK_REPO/scrpits/continue_th_rag_temporal583_10_chunks_gpt.py" ;;
    index) run_pipeline json_to_gexf edge_embedding ;;
    answer) run_pipeline answer_generation_short ;;
    evaluate) run_pipeline evaluation_f1 ;;
    full-protocol) run_python "$TASK_REPO/scrpits/run_th_rag_temporal583_protocol.py" ;;
    full-protocol-v3) run_python "$TASK_REPO/scrpits/run_th_rag_temporal583_305_v3_qa.py" ;;
    full)
        if [ "${TH_RAG_REUSE_SHARED_GRAPH:-0}" = 1 ]; then
            echo "[phase 1/3] Import shared graph and index (job elapsed: ${SECONDS}s)"
            run_python "$TASK_REPO/scrpits/recover_th_rag_temporal583.py" import-shared
        else
            echo "[phase 1/3] Graph construction and index (job elapsed: ${SECONDS}s)"
            run_pipeline graph_build
        fi
        echo "[phase 2/3] Short answers (job elapsed: ${SECONDS}s)"
        run_pipeline answer_generation_short
        echo "[phase 3/3] Local evaluation (job elapsed: ${SECONDS}s)"
        run_pipeline evaluation_f1
        ;;
esac
