#!/bin/bash
# The start-state experiment (stop_startstate.py) on HIP 4 (0000:f5:00.0, amd-smi GPU 7): gemm_pb 3 runs and
# gemm_short, gemm_lp, read1g, read64 2 runs each, from cold, hot0 and hot60, ~4.5 h -> results/stop/startstate.
# Another user holds amd-smi GPU 0 (0000:05) on this node, so only this GPU is required to be idle; the node log
# records every GPU's power and processes every 10 s to show what else ran.
# Start from projects/benchmarking/mre:  tmux new-session -d -s ss "$(pwd)/results/stop/logs/chain_startstate.sh"
cd "$(dirname "$0")/../../.."
unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
L=results/stop/logs
G=4      # HIP index
AMD=7    # the same GPU in amd-smi's numbering
BDF=0000:f5:00.0
N=startstate
fail() { echo "FAILED: $1 ($(date -u +%T))" > $L/chain_${N}_done.txt; pkill -INT -f "pm_sampler --bdf $BDF"; exit 1; }

amd-smi process > $L/amd_smi_before_$N.txt 2>&1
python3 node_idle.py --gpus $AMD > $L/idle_before_$N.txt 2>&1 || fail "GPU $AMD is busy at the start (idle_before_$N.txt)"
{ amd-smi list
  while true; do
    echo "=== $(date +%s.%N) $(date -u +%FT%TZ)"
    cat /proc/loadavg
    amd-smi process
    amd-smi metric --power
    sleep 10
  done; } > $L/node_$N.log 2>&1 &
NODE=$!
trap 'kill $NODE 2>/dev/null' EXIT
T=$L/chain_${N}_times.txt
echo "chain_$N start $(date -u +%FT%TZ)" > $T
export HIP_VISIBLE_DEVICES=$G

python3 stop_startstate.py > $L/startstate.log 2>&1 || fail "startstate (startstate.log)"
echo "startstate done $(date -u +%FT%TZ)" >> $T

amd-smi process > $L/amd_smi_after_$N.txt 2>&1
echo "end $(date -u +%FT%TZ)" >> $T
echo "CHAIN_${N} DONE ($(date -u +%T))" > $L/chain_${N}_done.txt
