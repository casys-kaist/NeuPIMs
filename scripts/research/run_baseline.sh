#!/usr/bin/env bash
set -euo pipefail

SIM="./build/bin/Simulator"
CONFIG=""
MEM_CONFIG=""
CLI_CONFIG=""
MODEL_CONFIG=""
SYS_CONFIG=""
OUT_DIR="results/research"
LABEL="baseline"
TIMEOUT_SECONDS=""

usage() {
  cat <<'USAGE'
Usage:
  scripts/research/run_baseline.sh \
    --sim /path/to/Simulator \
    --config hardware.json \
    --mem-config memory.json \
    --cli-config workload.csv \
    --model-config model.json \
    --sys-config system.json \
    [--out-dir results/research] \
    [--label baseline] \
    [--timeout seconds]
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --sim)
      SIM="$2"
      shift 2
      ;;
    --config)
      CONFIG="$2"
      shift 2
      ;;
    --mem-config)
      MEM_CONFIG="$2"
      shift 2
      ;;
    --cli-config)
      CLI_CONFIG="$2"
      shift 2
      ;;
    --model-config)
      MODEL_CONFIG="$2"
      shift 2
      ;;
    --sys-config)
      SYS_CONFIG="$2"
      shift 2
      ;;
    --out-dir)
      OUT_DIR="$2"
      shift 2
      ;;
    --label)
      LABEL="$2"
      shift 2
      ;;
    --timeout)
      TIMEOUT_SECONDS="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage
      exit 2
      ;;
  esac
done

if [[ -z "$CONFIG" || -z "$MEM_CONFIG" || -z "$CLI_CONFIG" || -z "$MODEL_CONFIG" || -z "$SYS_CONFIG" ]]; then
  usage
  exit 2
fi

if [[ ! -x "$SIM" ]]; then
  echo "Simulator not executable: $SIM" >&2
  exit 2
fi

timestamp="$(date +%Y%m%d_%H%M%S)"
run_dir="${OUT_DIR%/}/${timestamp}_${LABEL}"
log_dir="$run_dir/log"
mkdir -p "$log_dir" "$run_dir/config"

cp "$CONFIG" "$run_dir/config/hardware.json"
cp "$MEM_CONFIG" "$run_dir/config/memory.json"
cp "$CLI_CONFIG" "$run_dir/config/workload.csv"
cp "$MODEL_CONFIG" "$run_dir/config/model.json"
cp "$SYS_CONFIG" "$run_dir/config/system.json"

cmd=(
  "$SIM"
  --config "$CONFIG"
  --mem_config "$MEM_CONFIG"
  --cli_config "$CLI_CONFIG"
  --model_config "$MODEL_CONFIG"
  --sys_config "$SYS_CONFIG"
  --log_dir "$log_dir"
)

printf '%q ' "${cmd[@]}" > "$run_dir/command.txt"
printf '\n' >> "$run_dir/command.txt"

if [[ -n "$TIMEOUT_SECONDS" ]]; then
  /usr/bin/time -p -o "$run_dir/time.txt" timeout "$TIMEOUT_SECONDS" "${cmd[@]}" \
    > "$run_dir/stdout.log" 2>&1
else
  /usr/bin/time -p -o "$run_dir/time.txt" "${cmd[@]}" > "$run_dir/stdout.log" 2>&1
fi

if [[ -f "$log_dir/results/memory_summary.csv" ]]; then
  cp "$log_dir/results/memory_summary.csv" "$run_dir/memory_summary.csv"
fi

echo "$run_dir"
