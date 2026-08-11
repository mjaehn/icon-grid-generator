#!/usr/bin/env bash
# Generate an ICON grid to NetCDF and log timing/memory/storage metrics.
#
# Usage: scripts/benchmark_grid.sh --grid=R2B10 [options]
#
# Wraps scripts/benchmark_grid.py: parses --grid and --log itself, forwards
# every other flag straight through to the Python driver, and appends the
# resulting row to a Markdown table log file (creating it with a header on
# first use).
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: scripts/benchmark_grid.sh --grid=R2B10 [options]

Generates an ICON grid, exports it to NetCDF, and appends a row with timing,
memory, and storage metrics to a log file.

Options:
  --grid=NAME            ICON grid name, e.g. R2B10 (required)
  --log=PATH             Log file to append to (default: profiling/benchmark.log)

Forwarded to scripts/benchmark_grid.py:
  --output=PATH          NetCDF output path
  --work-dir=PATH        Checkpoint directory
  --fields=PROFILE       NetCDF field profile (default: full)
  --accelerator=NAME     auto|numpy|numba (default: auto)
  --max-cells=N          Safety cap on cell count (default: unbounded)
  --chunk-size=N         Streaming chunk size
  --no-resume            Disable checkpoint resume
  --keep-checkpoints     Keep the checkpoint directory after a successful export
  --metrics-out=PATH     Also write machine-readable metrics as JSON

  -h, --help             Show this help
EOF
}

grid=""
log="profiling/benchmark.log"
py_args=()

for arg in "$@"; do
  case "$arg" in
    --grid=*) grid="${arg#*=}" ;;
    --log=*) log="${arg#*=}" ;;
    -h|--help) usage; exit 0 ;;
    *) py_args+=("$arg") ;;
  esac
done

if [[ -z "$grid" ]]; then
  echo "error: --grid=<name> is required (e.g. --grid=R2B10)" >&2
  usage >&2
  exit 1
fi

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x .venv/bin/python ]]; then
    PYTHON=.venv/bin/python
  else
    PYTHON=python3
  fi
fi

mkdir -p "$(dirname "$log")"
if [[ ! -f "$log" ]]; then
  {
    echo "| Grid | Resolution | Cells | Generation | NetCDF export | Total | Peak RSS | Checkpoint storage | NetCDF storage |"
    echo "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
  } >> "$log"
fi

echo "Generating $grid (log: $log) ..." >&2
row="$("$PYTHON" scripts/benchmark_grid.py --grid="$grid" "${py_args[@]}")"
echo "$row" >> "$log"
echo "$row"
echo "Logged to $log" >&2
