#!/bin/bash
# Level shifts and the fabric, memory, SoC and link clocks: read64 for 1800 s from idle-cold on GPU A
# (HIP 4), with the sampler keeping every firmware table field (stop_common._raw_fields), about 35 min
# -> results/stop/clocks; then stop_shifts on it. Node log: logs/node13.log. Start from projects/benchmarking/mre:
#   tmux new-session -d -s stopchain13 "$(pwd)/results/stop/logs/chain13.sh"
cd "$(dirname "$0")/../../.."
unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
L=results/stop/logs
N=13
fail() { echo "FAILED: $1 ($(date -u +%T))" > $L/chain${N}_done.txt; pkill -INT -f "pm_sampler --bdf 0000:f5:00.0"; exit 1; }
amd-smi process > $L/amd_smi_before$N.txt 2>&1
python3 node_idle.py --gpus all > $L/idle_before$N.txt 2>&1 || fail "the node is busy at the start (idle_before$N.txt)"

{ amd-smi list
  while true; do
    echo "=== $(date +%s.%N) $(date -u +%FT%TZ)"
    cat /proc/loadavg
    amd-smi process
    amd-smi metric --power
    sleep 10
  done; } > $L/node$N.log 2>&1 &
NODE=$!
trap 'kill $NODE 2>/dev/null' EXIT
echo "chain$N start $(date -u +%FT%TZ)" > $L/chain${N}_times.txt

HIP_VISIBLE_DEVICES=4 python3 stop_start.py --mode cold --seconds 1800 --procs 1 --kernels read64 \
  --out results/stop/clocks > $L/clocks$N.log 2>&1 || fail "read64 (clocks$N.log)"
amd-smi process > $L/amd_smi_after$N.txt 2>&1
python3 stop_shifts.py clocks --out results/stop/shifts/clocks > $L/shifts$N.log 2>&1 || fail "stop_shifts (shifts$N.log)"
echo "end $(date -u +%FT%TZ)" >> $L/chain${N}_times.txt
echo "CHAIN$N DONE ($(date -u +%T))" > $L/chain${N}_done.txt
