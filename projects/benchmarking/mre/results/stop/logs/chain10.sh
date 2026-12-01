#!/bin/bash
# Stage 1 of stopping_method.md, on its own GPU while chains 8 and 9 run on GPU A: 10 s dry runs of stop_repeat and stop_nested
# (into /tmp, deleted after), then stop_repeat.py: 6 kernels x 5 cold 900 s repeats, one allocation
# per kernel, HIP 1 (0000:05:00.0, socket 0; chains 8 and 9 hold GPU A), about 10 h -> results/stop/repeat. Node log: logs/node10.log.
# Chains 10, 11 and 12 run one after the other; start from projects/benchmarking/mre:
#   L=$(pwd)/results/stop/logs; tmux new-session -d -s stopchain1012 "$L/chain10.sh; $L/chain11.sh; $L/chain12.sh"
cd "$(dirname "$0")/../../.."
# a ROCR_/CUDA_VISIBLE_DEVICES inherited from the launching shell would hide the GPUs HIP_VISIBLE_DEVICES picks
unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
L=results/stop/logs
G=1      # HIP index
AMD=0    # the same GPU in amd-smi's numbering
BDF=0000:05:00.0
N=10
fail() { echo "FAILED: $1 ($(date -u +%T))" > $L/chain${N}_done.txt; pkill -INT -f "pm_sampler --bdf $BDF"; exit 1; }

amd-smi process > $L/amd_smi_before$N.txt 2>&1
amd-smi process -g $AMD | grep -q "No running processes detected" || fail "a process is on HIP $G at the start"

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

D=/tmp/stop_dry$N
rm -rf $D
HIP_VISIBLE_DEVICES=$G python3 stop_repeat.py --kernels gemm_pb,read64 --reps 2 --seconds 10 --scale 0.05 --out $D/repeat \
  > $L/dry${N}_repeat.log 2>&1 || fail "dry run stop_repeat (dry${N}_repeat.log)"
HIP_VISIBLE_DEVICES=$G python3 stop_nested.py --procs 2 --kernels gemm_pb,read64 --scale 0.05 --out $D/nested \
  > $L/dry${N}_nested.log 2>&1 || fail "dry run stop_nested (dry${N}_nested.log)"
python3 -c "
import glob, json, sys
r = glob.glob('$D/repeat/*_r1_replays.npz'); n = json.load(open('$D/nested/summary.json'))
assert len(r) == 2 and set(n) == {'gemm_pb', 'read64'}, (r, list(n))
print('dry runs ok')" >> $L/dry${N}_nested.log 2>&1 || fail "dry run outputs (dry${N}_nested.log)"
rm -rf $D
echo "dry runs done $(date -u +%FT%TZ)" >> $L/chain${N}_times.txt

HIP_VISIBLE_DEVICES=$G python3 stop_repeat.py > $L/repeat$N.log 2>&1 || fail "stop_repeat (repeat$N.log)"
amd-smi process > $L/amd_smi_after$N.txt 2>&1
echo "end $(date -u +%FT%TZ)" >> $L/chain${N}_times.txt
echo "CHAIN$N DONE ($(date -u +%T))" > $L/chain${N}_done.txt
