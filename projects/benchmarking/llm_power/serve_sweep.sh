#!/usr/bin/env bash
# Online serving sweep with 1 ms power/clock sampling.
#
#   VLLM_ROCM_USE_AITER=1 HIP_VISIBLE_DEVICES=4 ./serve_sweep.sh results/qwen3_serve_aiter
#
# Starts `vllm serve`, then runs `vllm bench serve --dataset-name random` at several
# concurrencies (closed loop, request rate inf) and several Poisson request rates. Each
# point is one phase in <out>/phases.json. A phase's marker brackets the whole bench client
# including its ~30 s startup, so phases carry "refine": "busy" and analyze_phases.py narrows
# them to the first..last busy window. Env: MODEL, TP, PORT, IN_LEN, OUT_LEN, BDF, SERVE_ARGS.
set -euo pipefail

OUT=$(realpath -m "${1:?usage: serve_sweep.sh OUT_DIR}")
HERE=$(cd "$(dirname "$0")" && pwd)
MRE=$HERE/../mre
MODEL=${MODEL:-Qwen/Qwen3-30B-A3B}
TP=${TP:-1}
PORT=${PORT:-8199}
IN_LEN=${IN_LEN:-1024}
OUT_LEN=${OUT_LEN:-256}
CONCURRENCIES=${CONCURRENCIES:-"1 8 32 128"}
RATES=${RATES:-"2 8 32"}
RATE_SECONDS=${RATE_SECONDS:-20}
mkdir -p "$OUT/bench"
MARKS=$OUT/marks.jsonl
: > "$MARKS"

mono() { python3 -c 'import time; print(time.monotonic_ns())'; }

if [[ -z "${BDF:-}" ]]; then
    BDF=$(cd "$MRE" && python3 -c "from timing_common import pm_sampler as pm; print(','.join(pm.bdfs_of_visible_devices($TP)))")
fi
echo "model $MODEL  tp $TP  sampling $BDF"

cleanup() {
    [[ -n "${SERVER:-}" ]] && kill -TERM "$SERVER" 2>/dev/null && wait "$SERVER" 2>/dev/null || true
    for p in ${SAMPLERS:-}; do kill -TERM "$p" 2>/dev/null || true; done
    for p in ${SAMPLERS:-}; do wait "$p" 2>/dev/null || true; done
}
trap cleanup EXIT

# shellcheck disable=SC2086
vllm serve "$MODEL" --port "$PORT" --tensor-parallel-size "$TP" --dtype bfloat16 \
    --max-model-len $((IN_LEN + OUT_LEN + 64)) --no-enable-prefix-caching ${SERVE_ARGS:-} \
    > "$OUT/server.log" 2>&1 &
SERVER=$!
echo "waiting for server (log: $OUT/server.log)"
for _ in $(seq 1 900); do
    curl -sf "localhost:$PORT/health" >/dev/null && break
    kill -0 "$SERVER" 2>/dev/null || { echo "server died"; tail -30 "$OUT/server.log"; exit 1; }
    sleep 1
done
curl -sf "localhost:$PORT/health" >/dev/null || { echo "server not ready"; exit 1; }

bench() {  # name num_prompts rate concurrency
    local name=$1 n=$2 rate=$3 conc=$4
    local args=(--backend vllm --model "$MODEL" --port "$PORT" --dataset-name random
                --random-input-len "$IN_LEN" --random-output-len "$OUT_LEN" --ignore-eos
                --num-prompts "$n" --request-rate "$rate" --seed 0 --save-result
                --result-dir "$OUT/bench" --result-filename "$name.json")
    [[ "$conc" != "none" ]] && args+=(--max-concurrency "$conc")
    local t0 t1
    t0=$(mono)
    (cd /tmp && vllm bench serve "${args[@]}") > "$OUT/bench/$name.log" 2>&1
    t1=$(mono)
    python3 - "$MARKS" "$name" "$t0" "$t1" "$n" "$rate" "$conc" "$OUT/bench/$name.json" <<'EOF'
import json, sys
marks, name, t0, t1, n, rate, conc, res = sys.argv[1:]
r = json.load(open(res))
keep = ("duration", "completed", "request_throughput", "input_throughput", "output_throughput",
        "mean_ttft_ms", "p99_ttft_ms", "mean_tpot_ms", "p99_tpot_ms", "mean_itl_ms")
rec = dict(name=name, kind="serve", refine="busy", t_start_ns=int(t0), t_end_ns=int(t1),
           num_prompts=int(n), request_rate=rate, max_concurrency=conc,
           **{k: r[k] for k in keep if k in r})
rec["out_tok_per_s"] = r.get("output_throughput")
rec["in_tok_per_s"] = r.get("input_throughput")
open(marks, "a").write(json.dumps(rec) + "\n")
print(f"{name:10s} {r.get('duration', 0):6.1f} s  out {r.get('output_throughput', 0):8.0f} tok/s  "
      f"TTFT {r.get('mean_ttft_ms', 0):7.1f} ms  TPOT {r.get('mean_tpot_ms', 0):6.2f} ms")
EOF
}

# warm-up, before sampling starts
bench warmup 64 inf 32 > /dev/null
rm -f "$OUT/bench/warmup.json"
: > "$MARKS"

SAMPLERS=""
IFS=, read -ra BDFS <<< "$BDF"
for b in "${BDFS[@]}"; do
    (cd "$MRE" && exec python3 -m timing_common.pm_sampler --bdf "$b" --out "$OUT/pm_${b//[:.]/_}.npz") &
    SAMPLERS="$SAMPLERS $!"
done
sleep 1

for c in $CONCURRENCIES; do
    n=$(( c * 10 > 16 ? c * 10 : 16 ))
    bench "conc_$c" "$n" inf "$c"
done
for r in $RATES; do
    bench "rate_$r" $(( r * RATE_SECONDS )) "$r" none
done

sleep 1
for p in $SAMPLERS; do kill -TERM "$p"; done
for p in $SAMPLERS; do wait "$p"; done
SAMPLERS=""

python3 - "$OUT" "$MODEL" "$TP" "$BDF" <<'EOF'
import json, os, sys, vllm
out, model, tp, bdf = sys.argv[1:]
phases = [json.loads(l) for l in open(os.path.join(out, "marks.jsonl"))]
bdfs = bdf.split(",")
meta = dict(model=model, tp=int(tp), bdfs=bdfs, vllm_version=vllm.__version__,
            env={k: v for k, v in os.environ.items()
                 if k.startswith(("VLLM_ROCM_USE_AITER", "AITER", "HIP_VISIBLE", "VLLM_"))},
            settings=dict(serve_args=os.environ.get("SERVE_ARGS", ""), prefix_caching=False,
                          in_len=int(os.environ.get("IN_LEN", 1024)),
                          out_len=int(os.environ.get("OUT_LEN", 256))),
            pm_files={b: f"pm_{b.replace(':', '_').replace('.', '_')}.npz" for b in bdfs},
            phases=phases)
json.dump(meta, open(os.path.join(out, "phases.json"), "w"), indent=1)
print("wrote", out)
EOF
