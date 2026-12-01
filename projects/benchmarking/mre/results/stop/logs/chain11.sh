#!/bin/bash
# Stage 3 of stopping_method.md. After chain 10: stop_story.py (CPU) fixes each kernel's block length
# from the repeats, then stop_nested.py: 6 processes x 4 kernels x 8 rings x 2 rounds, HIP 1 (0000:05:00.0, socket 0; chains 8 and 9 hold GPU A),
# about 3 h -> results/stop/nested; then the figures again. Node log: logs/node11.log.
# Started by chain_watch.sh once the node is idle; chain12.sh follows in the same tmux session.
cd "$(dirname "$0")/../../.."
unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
L=results/stop/logs
G=1      # HIP index
AMD=0    # the same GPU in amd-smi's numbering
BDF=0000:05:00.0
N=11
fail() { echo "FAILED: $1 ($(date -u +%T))" > $L/chain${N}_done.txt; pkill -INT -f "pm_sampler --bdf $BDF"; exit 1; }

grep -q "CHAIN10 DONE" $L/chain10_done.txt 2>/dev/null || fail "chain 10 did not finish"
amd-smi process > $L/amd_smi_before$N.txt 2>&1
python3 node_idle.py --gpus $AMD > $L/idle_before$N.txt 2>&1 || fail "HIP $G is busy at the start (idle_before$N.txt)"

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

python3 stop_story.py > $L/story${N}a.log 2>&1 || fail "stop_story before the nested runs (story${N}a.log)"
python3 -c "import json; p = json.load(open('results/stop/story/params.json')); print({k: p[k]['block_s'] for k in ('gemm_pb', 'gemm_short', 'read64', 'skinny64_nt')})" \
  >> $L/chain${N}_times.txt 2>&1
HIP_VISIBLE_DEVICES=$G python3 stop_nested.py --procs 6 > $L/nested$N.log 2>&1 || fail "stop_nested (nested$N.log)"
amd-smi process > $L/amd_smi_after$N.txt 2>&1
python3 stop_story.py > $L/story${N}b.log 2>&1 || fail "stop_story after the nested runs (story${N}b.log)"
echo "end $(date -u +%FT%TZ)" >> $L/chain${N}_times.txt
echo "CHAIN$N DONE ($(date -u +%T))" > $L/chain${N}_done.txt
