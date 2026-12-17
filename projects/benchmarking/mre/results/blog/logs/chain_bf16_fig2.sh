#!/bin/bash
# BF16 Figure 2 trace on ROCr 5 = 0000:85:00.0 (all three panels in one capture), then the CSV for the figure.
# Start from projects/benchmarking/mre:  tmux new-session -d -s bf16fig2 "$(pwd)/results/blog/logs/chain_bf16_fig2.sh"
cd "$(dirname "$0")/../../.."
unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
L=results/blog/logs/bf16
T=$L/times.txt
D=results/blog/timeline_bf16_dec15
if python3 blog_common.py --idle 0000:85:00.0 --free-gb 20 > $L/check_fig2.txt 2>&1; then
  echo "fig2 start $(date -u +%FT%TZ)" >> $T
  ROCR_VISIBLE_DEVICES=5 BLOG_TRACE=1 rocprofv3 --sys-trace --selected-regions --output-format csv -d $D -o trace \
    -- python3 blog_timeline.py $D > $L/fig2.log 2>&1
  echo "fig2 end $(date -u +%FT%TZ) rc $?" >> $T
  python3 blog_timeline.py $D $D/timeline.csv > $L/fig2_extract.log 2>&1
  echo "fig2 extract rc $?" >> $T
else
  echo "fig2 SKIPPED $(date -u +%FT%TZ): $(cat $L/check_fig2.txt)" >> $T
fi
