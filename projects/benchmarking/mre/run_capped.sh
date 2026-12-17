#!/usr/bin/env bash
# Every clock-cap experiment of the 15 December blog sweep, once per cap, after the cap was set by hand
# on all eight GPUs. Each experiment runs on the GPU (HIP_VISIBLE_DEVICES) of its uncapped run and
# writes next to it, tagged with the cap's label. The GPU queues run in parallel; ~45 min in total.
#
#   ./run_capped.sh sclk2080        # after: amd-smi set -g <0..7> -L sclk max 2080
set -u
L=${1:?usage: run_capped.sh <label, e.g. sclk2080>}
cd "$(dirname "$0")"
R=results/blog
AITER=${AITER_REPO:-$(cd ../../../.. && pwd)/aiter}
LOG=$R/capped_logs/$L
mkdir -p "$LOG"

tile() { python3 blog_tile_flip.py --groups "$1" --suffix "_$L" --out "$R/tile_flip_dec15/$1"; }
sweep() { PYTHONPATH=$AITER python3 blog_triton_sweep.py --groups "$1" --block-s 2 --rounds 3 --suffix "_$L" --out "${2:-$R/triton_sweep_dec15/$1}"; }
att() { python3 blog_att_clock.py --tag "$1_steady_$L" --variant "$1" --target-cu 0 --warm-s 120 --reps 1 --gap-s 0 \
        --dispatch-range "[400000-400003]" --out "$R/att_clock_dec15"; }

queue() {  # queue <HIP device> <commands...>
  local dev=$1; shift
  ( export HIP_VISIBLE_DEVICES=$dev
    for cmd in "$@"; do echo "=== $(date +%T) $cmd"; eval "$cmd"; done
    echo "=== $(date +%T) done" ) > "$LOG/hip$dev.log" 2>&1 &
}

queue 0 "tile llama70b_qkv_m2048" "sweep llama70b_qkv_m2048"
queue 1 "tile qwen3_32b_down_m4096" "sweep qwen3_14b_down_m4096"
queue 2 "python3 blog_strip.py --label $L --conds gemm_pb,gemm_pb_loop_no_global,gemm_pb_loop_no_lds,gemm_pb_no_lds --out $R/strip_lds_dec15" \
        "tile llama8b_qkv_m4096" "sweep llama70b_gateup_m4096"
queue 3 "python3 blog_fills_model.py --suffix _$L --out $R/fills_model_dec15" "tile llama405b_qkv_m1024" "sweep llama8b_o_m4096"
queue 4 "python3 blog_edge_mask.py --suffix _$L --out $R/edge_mask_dec15" "python3 blog_moe_mask.py --suffix _$L --out $R/moe_mask_dec15" \
        "att full" "att loop_no_global" "att no_lds" "tile nemotronh8b_up_m1024" "sweep nh56_down_m4096"
queue 5 "sweep nh56_down_m8192"
queue 6 "sweep llama70b_down_m4096 $R/triton_sweep_dec15"
wait
echo "all queues done: $LOG"
