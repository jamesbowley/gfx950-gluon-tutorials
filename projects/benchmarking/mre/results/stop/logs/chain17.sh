#!/bin/bash
# Level shifts in the 64 MiB read: load type against launch shape. Six 1800 s cold runs at once, about
# 40 min -> results/stop/longsets4, then stop_longsets.py --summary. Standard rings (9 sets).
#   HIP 3 (15)  default loads, standard shape (the known case)    HIP 0 (75)  .cg loads, standard shape
#   HIP 1 (05)  default loads, tuned shape                        HIP 4 (f5)  .cg loads, tuned shape
#   HIP 2 (65)  default loads, 1 program per CU (16 loads each)   HIP 6 (e5)  default loads, 16 per CU (1 load each)
# Node log: logs/node17.log. Start from projects/benchmarking/mre:
#   tmux new-session -d -s stopchain17 "$(pwd)/results/stop/logs/chain17.sh"
cd "$(dirname "$0")/../../.."
unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
L=results/stop/logs
N=17
fail() { echo "FAILED: $1 ($(date -u +%T))" > $L/chain${N}_done.txt; for b in f5 e5 05 65 75 15; do pkill -INT -f "pm_sampler --bdf 0000:$b:00.0"; done; exit 1; }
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

S=${SECONDS_PER_RUN:-1800}; O=${OUT_DIR:-results/stop/longsets4}; C=${COOL_SCALE:-1}
PIDS=""
run() { HIP_VISIBLE_DEVICES=$1 python3 stop_longsets.py --kernel $2 --sets $3 --seconds $S --scale $C --out $O > $L/longsets${N}_hip$1.log 2>&1 & PIDS="$PIDS $!"; }
run 3 read64pl_std 0
run 0 read64cg_std 0
run 1 read64pl_tuned 0
run 4 read64nt 0
run 2 read64pl_ppc1 0
run 6 read64pl_ppc16 0
BAD=0
for p in $PIDS; do wait $p || BAD=1; done     # the runs only: a bare wait would also wait for the node log
[ $BAD -eq 0 ] || fail "a run failed (longsets${N}_hip*.log)"
amd-smi process > $L/amd_smi_after$N.txt 2>&1
python3 stop_longsets.py --summary --out $O > $L/shifts$N.log 2>&1 || fail "summary (shifts$N.log)"
echo "end $(date -u +%FT%TZ)" >> $L/chain${N}_times.txt
echo "CHAIN$N DONE ($(date -u +%T))" > $L/chain${N}_done.txt
