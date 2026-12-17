#!/bin/bash
# The known-change test (blog_naive.py --known-change) and the GLM-5 rotation check, each kernel on the GPU of its
# Figure 1 run:
#   ROCr 4 = 0000:f5:00.0: GLM-5 small-tensor rotation check (blog_glm5_rotate.py), then glm5_direct
#   ROCr 7 = 0000:95:00.0: gemm_pb_bf16          ROCr 5 = 0000:85:00.0: read1m (control)
#   ROCr 6 = 0000:e5:00.0: read64
# Before every step the GPU must look idle in sysfs (retried for up to 60 s while a previous process exits).
# Every step resumes: finished processes are skipped.
# Start from projects/benchmarking/mre:  tmux new-session -d -s known "$(pwd)/results/blog/logs/chain_known_change.sh"
cd "$(dirname "$0")/../../.."
unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
export PYTHONPATH="/home/jbowley/repos/aiter${PYTHONPATH:+:$PYTHONPATH}"
L=results/blog/logs/known_change
OUT=results/blog/known_change_dec16
mkdir -p $L
T=$L/times.txt
echo "chain start $(date -u +%FT%TZ)" >> $T

step() {   # step <ROCr> <BDF> <name> <command...>
  local rocr=$1 bdf=$2 name=$3; shift 3
  for i in $(seq 12); do
    python3 blog_common.py --idle $bdf --free-gb 20 > $L/check_$name.txt 2>&1 && break
    sleep 5
  done
  if ! python3 blog_common.py --idle $bdf --free-gb 20 > $L/check_$name.txt 2>&1; then
    echo "$name SKIPPED $(date -u +%FT%TZ): $(cat $L/check_$name.txt)" >> $T; return 1; fi
  echo "$name start $(date -u +%FT%TZ)" >> $T
  ROCR_VISIBLE_DEVICES=$rocr "$@" > $L/$name.log 2>&1
  local rc=$?
  echo "$name end $(date -u +%FT%TZ) rc $rc" >> $T
  return $rc
}
known() { python3 blog_naive.py --known-change --groups $1 --reps 10 --out $OUT --run-only; }

( step 4 0000:f5:00.0 glm5_rotate python3 blog_glm5_rotate.py --rounds 4 --block-s 5 --out results/blog/glm5_rotate_dec16
  step 4 0000:f5:00.0 glm5_direct known glm5_direct ) &
step 7 0000:95:00.0 gemm_pb_bf16 known gemm_pb_bf16 &
step 5 0000:85:00.0 read1m known read1m &
step 6 0000:e5:00.0 read64 known read64 &
wait
python3 blog_naive.py --known-change --summary --out $OUT > $L/summary.log 2>&1
echo "chain end $(date -u +%FT%TZ)" >> $T
echo "KNOWN CHANGE DONE ($(date -u +%T))" > $L/done.txt
