#!/usr/bin/env bash
#SBATCH --job-name=hypergraphrag-temporal583-full
#SBATCH --partition=4090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --chdir=/data/user/hd53286/jx/HyperGraphRAG
#SBATCH --output=/data/user/hd53286/jx/HyperGraphRAG/output/HyperGraphRAG_Temporal583_Full_job%j.bootstrap.out
#SBATCH --error=/data/user/hd53286/jx/HyperGraphRAG/output/HyperGraphRAG_Temporal583_Full_job%j.bootstrap.err
#SBATCH --open-mode=append

# A new583-question run on ONE frozen graph; no construction or graph repair.
# V2 protocol report: native candidate capacity, complete metrics, phase timings.
# sbatch THIS_SCRIPT [--resume ABSOLUTE_RUN_DIR]
set -euo pipefail
: "${SLURM_JOB_ID:?Submit this script with sbatch}"
TASK_ROOT=/data/user/hd53286/jx
TASK_REPO="$TASK_ROOT/HyperGraphRAG"
export TZ=Asia/Shanghai HYPERGRAPHRAG_EMBEDDING_BATCH_SIZE=16
export TH_RAG_API_ENV_FILE="$TASK_ROOT/api.env"
export TH_RAG_TIMEOUT_SECONDS="${TH_RAG_TIMEOUT_SECONDS:-600}"
export LLM_TUNNEL_LOGIN="${LLM_TUNNEL_LOGIN:-hd53286@176.1.13.2}"
export LLM_TUNNEL_PORT="${LLM_TUNNEL_PORT:-0}"
TASK_TAG=$(date +%Y%m%d_%H%M%S)
TASK_ATTEMPT="HyperGraphRAG_Temporal583_Full_${TASK_TAG}_job${SLURM_JOB_ID}"
if [ "$#" -eq 0 ]; then
    TASK_RUN="$TASK_REPO/output/$TASK_ATTEMPT"
    mkdir "$TASK_RUN"
    printf '%s\n' '{"kind":"HyperGraphRAG_TEMPORAL583_ONLINE_EVALUATION"}' > "$TASK_RUN/launcher.json"
elif [ "$#" -eq 2 ] && [ "$1" = --resume ]; then
    [[ "$2" = /* ]] || { echo 'Resume requires an absolute run path' >&2; exit 2; }
    TASK_RUN=$(realpath -e -- "$2")
    [[ "$TASK_RUN" = "$TASK_REPO/output/"* ]] || { echo 'Resume must point inside HyperGraphRAG/output' >&2; exit 2; }
    [ -f "$TASK_RUN/launcher.json" ] || { echo 'Missing online-run marker' >&2; exit 2; }
else
    echo "Usage: sbatch $0 [--resume ABSOLUTE_RUN_DIR]" >&2; exit 2
fi
printf 'HyperGraphRAG Temporal583 full experiment: %s\n' "$TASK_RUN"
TASK_PREFIX=$(basename -- "$TASK_RUN")
[[ "$TASK_PREFIX" =~ ^HyperGraphRAG_Temporal583_Full_[0-9]{8}_[0-9]{6}_job[0-9]+$ ]] || {
    echo 'Run directory must retain its method/dataset/timestamp/job name' >&2; exit 2;
}
mkdir -p "$TASK_RUN/logs" "$TASK_RUN/results"
# Slurm directives do not evaluate $(date). Move their already-open bootstrap
# files after the job starts; the scheduler file descriptors remain valid.
for TASK_EXT in out err; do
    TASK_BOOTSTRAP="$TASK_REPO/output/HyperGraphRAG_Temporal583_Full_job${SLURM_JOB_ID}.bootstrap.$TASK_EXT"
    if [ -f "$TASK_BOOTSTRAP" ]; then
        mv -- "$TASK_BOOTSTRAP" "$TASK_RUN/logs/${TASK_ATTEMPT}_slurm.$TASK_EXT"
    fi
    if [ -e "$TASK_RUN/run.$TASK_EXT" ] && [ ! -L "$TASK_RUN/run.$TASK_EXT" ]; then
        mv -- "$TASK_RUN/run.$TASK_EXT" "$TASK_RUN/logs/${TASK_ATTEMPT}_previous_run.$TASK_EXT"
    fi
    ln -sfn -- "logs/$TASK_ATTEMPT.$TASK_EXT" "$TASK_RUN/run.$TASK_EXT"
done
cp -- "$0" "$TASK_RUN/logs/${TASK_ATTEMPT}_submitted.sbatch"
exec >>"$TASK_RUN/logs/$TASK_ATTEMPT.out" 2>>"$TASK_RUN/logs/$TASK_ATTEMPT.err"

task_publish_named_outputs() {
    local task_exit=$? task_export_error=0 task_source task_suffix task_target
    trap - EXIT
    set +e
    local task_manifest="$TASK_RUN/results/${TASK_PREFIX}_output_files.tsv"
    printf 'file\tsource_relative_to_run\tsha256\n' > "$task_manifest.part" || task_export_error=1
    while read -r task_source task_suffix; do
        [ -f "$TASK_RUN/$task_source" ] || continue
        task_target="$TASK_RUN/results/${TASK_PREFIX}_$task_suffix"
        if cp -- "$TASK_RUN/$task_source" "$task_target.part" && mv -- "$task_target.part" "$task_target"; then
            printf '%s\t%s\t%s\n' "$(basename -- "$task_target")" "$task_source" \
                "$(sha256sum -- "$task_target" | awk '{print $1}')" >> "$task_manifest.part" || task_export_error=1
        else
            printf 'Named output export failed: %s\n' "$task_source" >&2
            task_export_error=1
        fi
    done <<'TASK_NAMED_OUTPUTS'
experiment_plan.json experiment_plan.json
experiment_status.json experiment_status.json
shared_graph_source.json shared_graph_source.json
protocol_timings.json protocol_timings.json
generated/temporal583_answers_short.json answers_short.json
evaluated/reassessment_v1/protocol_report.md protocol_report.md
evaluated/reassessment_v1/protocol_report.json protocol_report.json
evaluated/reassessment_v1/protocol_metrics.csv protocol_metrics.csv
evaluated/reassessment_v1/scores_583.json scores_583.json
evaluated/reassessment_v1/per_question_scores.csv per_question_scores.csv
evaluated/reassessment_v1/retrieval_delivery_metrics.json retrieval_delivery_metrics.json
evaluated/reassessment_v1/predictions_frozen.jsonl predictions_frozen.jsonl
evaluated/reassessment_v1/review_cases.csv review_cases.csv
evaluated/reassessment_v1/results_raw.json results_raw.json
evaluated/reassessment_v1/protocol_report_manifest.json protocol_report_manifest.json
TASK_NAMED_OUTPUTS
    mv -- "$task_manifest.part" "$task_manifest" || task_export_error=1
    printf 'Named outputs: %s/results/%s_*\n' "$TASK_RUN" "$TASK_PREFIX"
    printf 'Logs for this attempt: %s/logs/%s.{out,err}\n' "$TASK_RUN" "$TASK_ATTEMPT"
    printf 'Experiment exit code: %s; named-output export errors: %s\n' "$task_exit" "$task_export_error"
    if [ "$task_exit" -eq 0 ] && [ "$task_export_error" -ne 0 ]; then exit 74; fi
    exit "$task_exit"
}
trap task_publish_named_outputs EXIT
case "${LOAD_SHANGWANG:-0}" in
  1) if ! type module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi; module load shangwang ;;
  0) ;;
  *) echo 'LOAD_SHANGWANG must be0 or1' >&2; exit 2 ;;
esac
printf 'One frozen graph;583 fresh question positions; HTTP concurrency1; GPU batch16; job=%s\n' "$SLURM_JOB_ID"
bash "$TASK_REPO/scripts/run_gpu.sbatch" \
    "$TASK_REPO/scripts/run_hypergraphrag_temporal583_full.py" run --run-dir "$TASK_RUN"
