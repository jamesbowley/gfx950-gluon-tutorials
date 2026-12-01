#!/bin/bash
# Do the level shifts go away when every tensor is cold? Four 1800 s cold runs at once, about 40 min
# -> results/stop/longsets, then stop_shifts on them:
#   HIP 4 (f5, GPU A)  skinny64_nt, 63 sets      HIP 6 (e5)  skinny64_nt, standard ring (8 sets), control
#   HIP 1 (05)         read64, 100 sets          HIP 2 (65)  read64, standard ring (9 sets), control
# Node log: logs/node14.log. Start from projects/benchmarking/mre:
#   tmux new-session -d -s stopchain14 "$(pwd)/results/stop/logs/chain14.sh"
cd "$(dirname "$0")/../../.."
unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
L=results/stop/logs
N=14
fail() { echo "FAILED: $1 ($(date -u +%T))" > $L/chain${N}_done.txt; for b in f5 e5 05 65; do pkill -INT -f "pm_sampler --bdf 0000:$b:00.0"; done; exit 1; }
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

S=${SECONDS_PER_RUN:-1800}; O=${OUT_DIR:-results/stop/longsets}; C=${COOL_SCALE:-1}
PIDS=""
run() { HIP_VISIBLE_DEVICES=$1 python3 stop_longsets.py --kernel $2 --sets $3 --seconds $S --scale $C --out $O > $L/longsets${N}_hip$1.log 2>&1 & PIDS="$PIDS $!"; }
run 4 skinny64_nt 63
run 6 skinny64_nt 0
run 1 read64 100
run 2 read64 0
BAD=0
for p in $PIDS; do wait $p || BAD=1; done     # the runs only: a bare wait would also wait for the node log
[ $BAD -eq 0 ] || fail "a run failed (longsets${N}_hip*.log)"
amd-smi process > $L/amd_smi_after$N.txt 2>&1
python3 stop_shifts.py $O --out ${O/longsets/shifts\/longsets} > $L/shifts$N.log 2>&1 || fail "stop_shifts (shifts$N.log)"
echo "end $(date -u +%FT%TZ)" >> $L/chain${N}_times.txt
echo "CHAIN$N DONE ($(date -u +%T))" > $L/chain${N}_done.txt
