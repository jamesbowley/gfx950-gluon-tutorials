#!/bin/bash
# nvbench cold mode against steady state on GPU A (HIP 4, 0000:f5:00.0), about 2.5 h -> results/stop/nvb_cold:
# steady gemm_pb x3 (stop_long, 300 s from cool), nvb_cold.py (cold gemm_pb x6, preheat x3, flush sweep x3,
# empty, cold gemm_lp x3, rocprofv3 trace), steady gemm_lp x1, steady gemm_pb x1 (brackets the session).
# Node log: logs/node_nvb.log (no amd-smi in the loop: amd-smi list clears L2 on every busy GPU).
# Start from projects/benchmarking/mre:
#   L=$(pwd)/results/stop/logs; tmux new-session -d -s nvb "$L/chain_nvb.sh"
cd "$(dirname "$0")/../../.."
unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
L=results/stop/logs
O=results/stop/nvb_cold
G=4
BDF=0000:f5:00.0
N=nvb
fail() { echo "FAILED: $1 ($(date -u +%T))" > $L/chain_${N}_done.txt; pkill -INT -f "pm_sampler --bdf $BDF"; exit 1; }

amd-smi process > $L/amd_smi_before_$N.txt 2>&1
python3 node_idle.py --gpus all > $L/idle_before_$N.txt 2>&1 || fail "the node is busy at the start (idle_before_$N.txt)"

{ while true; do
    echo "=== $(date +%s.%N) $(date -u +%FT%TZ)"
    cat /proc/loadavg
    ls /sys/class/kfd/kfd/proc
    sleep 30
  done; } > $L/node_$N.log 2>&1 &
NODE=$!
trap 'kill $NODE 2>/dev/null' EXIT
echo "chain_$N start $(date -u +%FT%TZ)" > $L/chain_${N}_times.txt

step() {
  echo "$1 start $(date -u +%FT%TZ)" >> $L/chain_${N}_times.txt
  shift
  HIP_VISIBLE_DEVICES=$G "$@" || fail "$*"
}
step steady_pb3 python3 stop_long.py --kernels gemm_pb --reps 3 --out $O/steady > $L/nvb_steady_a.log 2>&1
step nvb_cold python3 nvb_cold.py > $L/nvb_cold.log 2>&1
step steady_lp python3 stop_long.py --kernels gemm_lp --reps 1 --out $O/steady > $L/nvb_steady_lp.log 2>&1
step steady_pb1 python3 stop_long.py --kernels gemm_pb --reps 1 --rep0 3 --out $O/steady > $L/nvb_steady_b.log 2>&1
python3 nvb_cold.py --summary > $L/nvb_summary.log 2>&1

amd-smi process > $L/amd_smi_after_$N.txt 2>&1
echo "chain_$N end $(date -u +%FT%TZ)" >> $L/chain_${N}_times.txt
echo CHAIN DONE > $L/chain_${N}_done.txt
