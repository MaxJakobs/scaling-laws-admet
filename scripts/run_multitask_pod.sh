#!/bin/bash
# Run the multitask sweep (run_multitask.py) on one rented Linux machine with an NVIDIA GPU.
# Usage: OUT=rerun scripts/run_multitask_pod.sh BIG SMALL [arguments for run_multitask.py]   (e.g. 2 1 on a 24 GB GPU pod)
#   BIG workers take the most expensive runs first, SMALL workers the cheapest; all share one queue
#   (claim files in $OUT/claims). Finished runs listed in $OUT/runs_shard*.csv are skipped.
# Memory decides how many workers fit, not the GPU. Measured on 2026-11-25: a worker holds about 4 GiB
# (Python, torch, CUDA, the cached held-out compounds) plus about 0.05 GiB per 1,000 training compounds,
# so 8 GiB at 85,000 compounds. A pod with 25 GB (23 GiB) takes 2 big + 1 small; 2 + 2 reached 22 GiB.
# The pod's limit:  cat /sys/fs/cgroup/memory.max 2>/dev/null || cat /sys/fs/cgroup/memory/memory.limit_in_bytes
# To stop one worker use kill -9 (Lightning catches a plain kill and trains on), then delete the claim file
# of the run it was on, or no other worker will take that run.
set -euo pipefail
cd "$(dirname "$0")/.."
B="${1:?number of workers that start with the largest runs}"
S="${2:?number of workers that start with the smallest runs}"
shift 2
PY="${PY:-python}"
OUT="${OUT:-rerun}"
if pgrep -f "[d]ata/processed $OUT --shard" >/dev/null; then
  echo "workers are already running - stop them first: pkill -9 -f '[d]ata/processed $OUT --shard'" >&2
  exit 1
fi
rm -rf "$OUT/claims"                             # no worker is alive, so every claim left behind is stale
mkdir -p "$OUT/claims" "$OUT/logs"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for i in $(seq 0 $((B + S - 1))); do
  if [ "$i" -lt "$B" ]; then q=big; else q=small; fi
  nohup "$PY" -I scripts/run_multitask.py data/processed "$OUT" --shard "$i/$((B + S))" --queue "$q" \
    --device cuda --threads 1 "$@" >> "$OUT/logs/pod_cuda_$i.log" 2>&1 < /dev/null &
done
echo "started $B big-first and $S small-first workers; logs in $OUT/logs"
