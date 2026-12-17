#!/bin/bash
# BF16 Figure 1 large column on ROCr 7 = 0000:95:00.0 (the GPU of the FP16 naive10 run and of the BF16 Figure 3
# run that sets its loop size). Resumes: finished processes are skipped.
# Start from projects/benchmarking/mre:  tmux new-session -d -s bf16fig1 "$(pwd)/results/blog/logs/chain_bf16_fig1.sh"
cd "$(dirname "$0")/../../.."
unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
export PYTHONPATH="/home/jbowley/repos/aiter${PYTHONPATH:+:$PYTHONPATH}"
L=results/blog/logs/bf16
T=$L/times.txt
BDF=0000:95:00.0
if python3 blog_common.py --idle $BDF --free-gb 20 > $L/check_fig1.txt 2>&1; then
  echo "fig1 start $(date -u +%FT%TZ)" >> $T
  ROCR_VISIBLE_DEVICES=7 python3 blog_naive.py --groups gemm_pb_bf16 --reps 10 --out results/blog/naive10_bf16 > $L/fig1.log 2>&1
  echo "fig1 end $(date -u +%FT%TZ) rc $?" >> $T
else
  echo "fig1 SKIPPED $(date -u +%FT%TZ): $(cat $L/check_fig1.txt)" >> $T
fi
echo "FIG1 DONE ($(date -u +%T))" > $L/fig1_done.txt
