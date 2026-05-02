#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="$ROOT_DIR/data-gen"
VENV_PYTHON="$ROOT_DIR/.venv/bin/python"
EVAL_SCRIPT="$ROOT_DIR/03_evaluate_qwen_context_sufficiency.py"
TESTING_CSV="$DATA_DIR/Autorater QA Dataset - Testing Set.csv"
OLLAMA_MODEL="${OLLAMA_MODEL:-qwen3.5:9b}"
TIMESTAMP="$(date -u +%Y%m%dT%H%M%SZ)"

if [[ ! -x "$VENV_PYTHON" ]]; then
  echo "Missing virtualenv python at $VENV_PYTHON" >&2
  exit 1
fi

if [[ ! -f "$EVAL_SCRIPT" ]]; then
  echo "Missing eval script at $EVAL_SCRIPT" >&2
  exit 1
fi

if [[ ! -f "$TESTING_CSV" ]]; then
  echo "Missing testing set CSV at $TESTING_CSV" >&2
  exit 1
fi

mapfile -t PROMPT_CSVS < <(
  "$VENV_PYTHON" - <<'PY' "$DATA_DIR"
import csv
import sys
from pathlib import Path

data_dir = Path(sys.argv[1])
for path in sorted(data_dir.glob("*.csv")):
    try:
        with path.open(newline="", encoding="utf-8", errors="replace") as f:
            reader = csv.reader(f)
            header = next(reader, [])
    except Exception:
        continue
    if "Query Template" in header:
        print(path)
PY
)

if [[ ${#PROMPT_CSVS[@]} -eq 0 ]]; then
  echo "No prompt CSVs found in $DATA_DIR" >&2
  exit 1
fi

echo "Found ${#PROMPT_CSVS[@]} prompt CSV(s) in $DATA_DIR"
echo "Using testing set: $TESTING_CSV"
echo "Using Ollama model: $OLLAMA_MODEL"

for prompt_csv in "${PROMPT_CSVS[@]}" ; do
  prompt_name="$(basename "$prompt_csv" .csv)"
  slug="$(
    printf '%s' "$prompt_name" \
      | tr '[:upper:]' '[:lower:]' \
      | sed -E 's/[^a-z0-9]+/_/g; s/^_+//; s/_+$//; s/_prompt$//; s/_query$//; s/_examples$//'
  )"
  if [[ -z "$slug" ]]; then
    slug="prompt"
  fi

  output_csv="$DATA_DIR/qwen_eval_testing_${slug}_details.csv"
  metrics_json="$DATA_DIR/qwen_eval_testing_${slug}_metrics.json"
  log_file="$DATA_DIR/qwen_eval_testing_${slug}_${TIMESTAMP}.log"

  echo
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Evaluating prompt: $prompt_csv"
  echo "Output CSV: $output_csv"
  echo "Metrics JSON: $metrics_json"
  echo "Log: $log_file"

  (
    cd "$ROOT_DIR"
    "$VENV_PYTHON" "$EVAL_SCRIPT" \
      --input_csv "$TESTING_CSV" \
      --examples_csv "$prompt_csv" \
      --output_csv "$output_csv" \
      --metrics_json "$metrics_json" \
      --ollama_model "$OLLAMA_MODEL"
  ) 2>&1 | tee "$log_file"
done

echo
echo "All prompt evaluations completed."
