#!/bin/bash
# Usage: [GPU=0] ./run.sh ['command to test']
#
# Runs l2probe on one GPU for 35 seconds and lists the moments its L2 was cleared.
# If a command is given, it is also run at every wall-clock second ending in 4,
# so anything it causes shows up at :x4, apart from any background activity.
#
# Example: ./run.sh 'amd-smi list --json'
set -e
cd "$(dirname "$0")"
[ l2probe -nt l2probe.hip ] || hipcc -O2 -o l2probe l2probe.hip

./l2probe 35 "${GPU:-0}" &
probe=$!

if [ $# -gt 0 ]; then
  sleep 2
  while kill -0 $probe 2>/dev/null; do
    while [ $(( $(date +%-S) % 10 )) -ne 4 ]; do sleep 0.05; done
    echo "  $(date +%T.%3N)  running: $1"
    sh -c "$1" >/dev/null 2>&1 || true
    sleep 1
  done
fi
wait $probe
