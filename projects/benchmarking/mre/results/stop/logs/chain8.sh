#!/bin/bash
# Start-state validation with stop_start.py, about 9 to 10 h; needs the whole node idle at the start.
# a. GPU A alone (HIP 4): 4 rounds from idle-cold, then 4 rounds back to back -> results/stop/start/alone
# b. 4 GPUs at once (HIP 3, 0, 7, 4), the same two commands per GPU in parallel -> results/stop/start/busy
# A node log (epoch, load average, amd-smi process, amd-smi metric --power every 10 s) runs throughout:
# logs/node8.log. Start from projects/benchmarking/mre:
#   tmux new-session -d -s stopchain8 "$(pwd)/results/stop/logs/chain8.sh"
cd "$(dirname "$0")/../../.."
# a ROCR_/CUDA_VISIBLE_DEVICES inherited from the launching shell would hide the GPUs HIP_VISIBLE_DEVICES picks
unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
L=results/stop/logs
S=results/stop/start
fail() { echo "FAILED: $1 ($(date -u +%T))" > $L/chain8_done.txt; exit 1; }
amd-smi process > $L/amd_smi_before8.txt 2>&1
[ "$(grep -c 'No running processes detected' $L/amd_smi_before8.txt)" -eq "$(grep -c '^GPU:' $L/amd_smi_before8.txt)" ] \
  || fail "a process is on a GPU at the start (amd_smi_before8.txt)"

{ amd-smi list
  while true; do
    echo "=== $(date +%s.%N) $(date -u +%FT%TZ)"
    cat /proc/loadavg
    amd-smi process
    amd-smi metric --power
    sleep 10
  done; } > $L/node8.log 2>&1 &
NODE=$!
trap 'kill $NODE 2>/dev/null' EXIT
echo "chain8 start $(date -u +%FT%TZ)" > $L/chain8_times.txt

for m in cold b2b; do
  HIP_VISIBLE_DEVICES=4 python3 stop_start.py --mode $m --procs 4 --out $S/alone > $L/start8_alone_$m.log 2>&1 || fail "alone $m"
done
amd-smi process > $L/amd_smi_mid8.txt 2>&1
echo "part b start $(date -u +%FT%TZ)" >> $L/chain8_times.txt

rm -f $L/chain8_failures.txt
for h in 3 0 7 4; do
  ( for m in cold b2b; do
      HIP_VISIBLE_DEVICES=$h python3 stop_start.py --mode $m --procs 4 --out $S/busy > $L/start8_busy_hip${h}_$m.log 2>&1 \
        || { echo "HIP $h $m ($(date -u +%T))" >> $L/chain8_failures.txt; exit 1; }
    done ) &
done
wait
amd-smi process > $L/amd_smi_after8.txt 2>&1
echo "end $(date -u +%FT%TZ)" >> $L/chain8_times.txt
[ -s $L/chain8_failures.txt ] && fail "part b: $(tr '\n' ' ' < $L/chain8_failures.txt)"
echo "CHAIN8 DONE ($(date -u +%T))" > $L/chain8_done.txt
