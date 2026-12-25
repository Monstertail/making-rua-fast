#!/usr/bin/env bash
# Each run owns its log tree, simulation driver and local IPC socket.
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 MUJOCO_GL=cgl I2RT_ROOT="$PWD/.cache/i2rt"
export PYTHONPATH="$PWD" MPLCONFIGDIR="$PWD/.cache/mpl"
mkdir -p runs
out="$(mktemp -d "$PWD/runs/online-XXXXXXXX")"
py=.venv/bin/python
printf 'Run folder %s\n' "$out"
live=()
case "${1:-replay}" in
  all)
    "$py" -u -m queue_eval.online_live --out "$out/live" --count 3 --start 6000 \
      --policies serial eager jit revalidation known online
    "$py" -u -m queue_eval.online_live --out "$out/overlap" --count 3 --start 6000 --policies overlap
    "$py" -u -m queue_eval.online_live --out "$out/paired" --count 7 --start 6003 \
      --policies revalidation known online overlap
    live=(--live "$out/live" "$out/overlap" "$out/paired")
    ;;
  replay) ;;
  *) echo "usage: bash queue_eval/reproduce_online.sh [all|replay]" >&2; exit 2 ;;
esac
"$py" -u -m queue_eval.online_eval --mode all --out "$out/grid" --workers 2
"$py" -m queue_eval.online_joint --out "$out/results"
"$py" -m queue_eval.online_report --grid "$out/grid" --out "$out/results" ${live[@]+"${live[@]}"}
printf 'Results in %s/results\n' "$out"
