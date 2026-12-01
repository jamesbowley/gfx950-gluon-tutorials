#!/bin/bash
# Are the level shifts caused by something else on the node? The same kernel (64 MiB read, default loads,
# standard shape and ring: the case with the most shifts) on six GPUs at once for 1800 s, with node_watch.py
# recording every process that holds a GPU context and host activity, 20 times a second
# -> results/stop/longsets5 (runs, watch.npz, watch_events.json), then the shift summary and watch.md.
# GPUs: HIP 3 (15), 0 (75), 1 (05), 4 (f5), 2 (65), 6 (e5). Node log: logs/node18.log.
# Start from projects/benchmarking/mre:  tmux new-session -d -s stopchain18 "$(pwd)/results/stop/logs/chain18.sh"
cd "$(dirname "$0")/../../.."
unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
L=results/stop/logs
N=18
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

S=${SECONDS_PER_RUN:-1800}; O=${OUT_DIR:-results/stop/longsets5}; C=${COOL_SCALE:-1}
PIDS=""
run() { HIP_VISIBLE_DEVICES=$1 python3 stop_longsets.py --kernel $2 --sets $3 --seconds $S --scale $C --out $O > $L/longsets${N}_hip$1.log 2>&1 & PIDS="$PIDS $!"; }
mkdir -p $O
python3 node_watch.py --out $O/watch > $L/watch$N.log 2>&1 &
WATCH=$!
trap 'kill $NODE $WATCH 2>/dev/null' EXIT
for h in 3 0 1 4 2 6; do run $h read64 0; done
BAD=0
for p in $PIDS; do wait $p || BAD=1; done     # the runs only: a bare wait would also wait for the node log
[ $BAD -eq 0 ] || fail "a run failed (longsets${N}_hip*.log)"
amd-smi process > $L/amd_smi_after$N.txt 2>&1
kill -INT $WATCH; wait $WATCH
python3 stop_longsets.py --summary --out $O > $L/shifts$N.log 2>&1 || fail "summary (shifts$N.log)"
python3 node_watch.py --analyse $O > $L/watch_analysis$N.log 2>&1 || fail "watch analysis (watch_analysis$N.log)"
echo "end $(date -u +%FT%TZ)" >> $L/chain${N}_times.txt
echo "CHAIN$N DONE ($(date -u +%T))" > $L/chain${N}_done.txt
