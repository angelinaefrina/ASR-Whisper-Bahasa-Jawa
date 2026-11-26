#!/usr/bin/env bash
# Reproduce the Whisper-small fine-tuning experiments.
#
# Usage (from the repository root):
#   bash scripts/run_finetuning.sh baseline
#   bash scripts/run_finetuning.sh single-fold 4
#   bash scripts/run_finetuning.sh fold1-grid
#   bash scripts/run_finetuning.sh cv 2 3 4 5
#   bash scripts/run_finetuning.sh all
#   bash scripts/run_finetuning.sh lr-grid
#   bash scripts/run_finetuning.sh aggregate
#   bash scripts/run_finetuning.sh plot
#   BEST_LR=1e-5 bash scripts/run_finetuning.sh epoch-grid
#   BEST_LR=1e-5 BEST_EPOCHS=5 bash scripts/run_finetuning.sh freeze
#   BEST_LR=1e-5 BEST_EPOCHS=5 bash scripts/run_finetuning.sh language
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ -x "$ROOT/.venv/Scripts/python.exe" ]]; then
  PYTHON_BIN="${PYTHON_BIN:-$ROOT/.venv/Scripts/python.exe}"
elif [[ -x "$ROOT/.venv/bin/python" ]]; then
  PYTHON_BIN="${PYTHON_BIN:-$ROOT/.venv/bin/python}"
else
  PYTHON_BIN="${PYTHON_BIN:-python}"
fi

CONFIG="configs/finetune/base.yaml"
RESULTS_ROOT="results/finetuning/runs"
CHECKPOINT_ROOT="checkpoints/finetuning"
SEED="${SEED:-42}"
HF_CACHE_DIR="${HF_CACHE_DIR:-../hf-cache}"

run_one() {
  local fold="$1" name="$2" group="$3" lr="$4" epochs="$5" freeze="$6" lang="$7"
  shift 7
  local run_dir="$RESULTS_ROOT/fold${fold}/${name}"
  local ckpt_dir="$CHECKPOINT_ROOT/fold${fold}/${name}"
  if [[ -f "$run_dir/run_summary.json" && -f "$ckpt_dir/best_model/config.json" ]]; then
    echo "[skip] fold${fold}/${name} already complete"
    return 0
  fi
  if [[ -e "$run_dir" || -e "$ckpt_dir" ]]; then
    echo "[error] partial artifacts exist for fold${fold}/${name}; remove them first" >&2
    return 2
  fi
  echo "[run] fold${fold}/${name} (group=$group lr=$lr epochs=$epochs freeze=$freeze lang=$lang)"
  "$PYTHON_BIN" src/train/finetune_whisper.py \
    --config "$CONFIG" \
    --fold "$fold" \
    --learning_rate "$lr" \
    --num_train_epochs "$epochs" \
    --freeze_encoder "$freeze" \
    --train_language "$lang" \
    --seed "$SEED" \
    --run_name "$name" \
    --experiment_group "$group" \
    --hf_cache_dir "$HF_CACHE_DIR" \
    --output_root "$RESULTS_ROOT" \
    --checkpoint_root "$CHECKPOINT_ROOT" \
    "$@"
}

aggregate() {
  "$PYTHON_BIN" src/train/aggregate_results.py
}

plot_results() {
  "$PYTHON_BIN" src/train/plot_results.py
}

baseline() {
  run_one 1 lr_1e-05_ep5_full_jw learning_rate 1e-5 5 false jw
  aggregate
}

lr_grid() {
  run_one 1 lr_5e-06_ep5_full_jw learning_rate 5e-6 5 false jw
  run_one 1 lr_1e-05_ep5_full_jw learning_rate 1e-5 5 false jw
  run_one 1 lr_3e-05_ep5_full_jw learning_rate 3e-5 5 false jw
}

best_lr_from_csv() {
  "$PYTHON_BIN" - "results/finetuning/metrics/fold1_experiments.csv" <<'PY' | tr -d '\r'
import sys
import pandas as pd

df = pd.read_csv(sys.argv[1])
sub = df[df["experiment_group"] == "learning_rate"].dropna(subset=["best_val_wer"])
if sub.empty:
    raise SystemExit("No learning-rate runs found")
row = sub.sort_values("best_val_wer").iloc[0]
print(f"{float(row['learning_rate']):.10g}")
PY
}

best_epochs_from_csv() {
  "$PYTHON_BIN" - "results/finetuning/metrics/fold1_experiments.csv" "$BEST_LR" <<'PY' | tr -d '\r'
import sys
import pandas as pd

df = pd.read_csv(sys.argv[1])
best_lr = float(sys.argv[2])
sub = df[
    df["experiment_group"].isin(["learning_rate", "epochs"])
    & (df["learning_rate"].astype(float) == best_lr)
].dropna(subset=["best_val_wer"])
if sub.empty:
    raise SystemExit("No epoch-grid runs found for the selected learning rate")
row = sub.sort_values("best_val_wer").iloc[0]
print(f"{float(row['num_train_epochs']):.10g}")
PY
}

best_config_from_csv() {
  "$PYTHON_BIN" - "results/finetuning/metrics/fold1_experiments.csv" <<'PY' | tr -d '\r'
import sys
import pandas as pd

df = pd.read_csv(sys.argv[1]).dropna(subset=["best_val_wer"])
if df.empty:
    raise SystemExit("No fold-1 results found")
row = df.sort_values("best_val_wer").iloc[0]
freeze = str(bool(row["freeze_encoder"])).lower()
print(
    f"{float(row['learning_rate']):.10g}|"
    f"{float(row['num_train_epochs']):g}|"
    f"{freeze}|{row['train_language']}"
)
PY
}

load_best_lr() {
  if [[ -z "${BEST_LR:-}" ]]; then
    BEST_LR="$(best_lr_from_csv)"
    echo "[selected] BEST_LR=$BEST_LR"
  fi
}

load_best_config() {
  if [[ -z "${BEST_LR:-}" || -z "${BEST_EPOCHS:-}" || -z "${BEST_FREEZE:-}" || -z "${BEST_LANG:-}" ]]; then
    refresh_best_config
  fi
}

refresh_best_config() {
  local selected
  selected="$(best_config_from_csv)"
  IFS='|' read -r BEST_LR BEST_EPOCHS BEST_FREEZE BEST_LANG <<< "$selected"
  echo "[selected] BEST_LR=$BEST_LR BEST_EPOCHS=$BEST_EPOCHS FREEZE=$BEST_FREEZE LANG=$BEST_LANG"
}

epoch_grid() {
  load_best_lr
  run_one 1 "ep3_lr${BEST_LR}_full_jw" epochs "$BEST_LR" 3 false jw
  run_one 1 "ep8_lr${BEST_LR}_full_jw" epochs "$BEST_LR" 8 false jw
}

freeze_run() {
  load_best_config
  run_one 1 "freeze_lr${BEST_LR}_ep${BEST_EPOCHS}_jw" freeze "$BEST_LR" "$BEST_EPOCHS" true jw
}

language_run() {
  load_best_config
  run_one 1 "id_lr${BEST_LR}_ep${BEST_EPOCHS}_full" language "$BEST_LR" "$BEST_EPOCHS" false id
}

cv_runs() {
  load_best_config
  local folds=("$@")
  if [[ ${#folds[@]} -eq 0 ]]; then
    folds=(2 3 4 5)
  fi
  for fold in "${folds[@]}"; do
    run_one "$fold" "cv_fold${fold}_lr${BEST_LR}_ep${BEST_EPOCHS}_${BEST_LANG}" cv \
      "$BEST_LR" "$BEST_EPOCHS" "$BEST_FREEZE" "$BEST_LANG" --evaluate_test true
  done
}

single_fold() {
  local fold="${1:-${FOLD:-1}}"
  load_best_config
  run_one "$fold" "cv_fold${fold}_lr${BEST_LR}_ep${BEST_EPOCHS}_${BEST_LANG}" cv \
    "$BEST_LR" "$BEST_EPOCHS" "$BEST_FREEZE" "$BEST_LANG" --evaluate_test true
  aggregate
}

fold1_grid() {
  lr_grid
  aggregate
  BEST_LR="$(best_lr_from_csv)"
  echo "[selected] BEST_LR=$BEST_LR"
  epoch_grid
  aggregate
  BEST_EPOCHS="$(best_epochs_from_csv)"
  echo "[selected] BEST_EPOCHS=$BEST_EPOCHS"
  freeze_run
  language_run
  aggregate
  refresh_best_config
  plot_results
}

case "${1:-help}" in
  baseline) baseline ;;
  single-fold) shift; single_fold "$@" ;;
  fold1-grid) fold1_grid ;;
  cv) shift; cv_runs "$@"; aggregate ;;
  all)
    fold1_grid
    cv_runs 2 3 4 5
    aggregate
    plot_results
    ;;
  lr-grid) lr_grid; aggregate ;;
  epoch-grid) epoch_grid; aggregate ;;
  freeze) freeze_run; aggregate ;;
  language) language_run; aggregate ;;
  aggregate) aggregate ;;
  plot) plot_results ;;
  help)
    sed -n '2,21p' "$0" | sed 's/^# \{0,1\}//'
    exit 0
    ;;
  *)
    sed -n '2,21p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
    ;;
esac
