# Run plan: the missing MI355X BF16 results

**Written December 17.** This is a handoff for running the BF16 reruns while the review of
[`README.md`](README.md) continues. It replaces `BF16_RERUN_LIST.md`.

**Why these are missing.** The December 15 BF16 chain covered plan items 1–5 of
`../revised-a-figure-1/BF16_UPDATE_PLAN.md`, which are the figures. Item 6, "remaining text and
tables", had no protocol and was flagged once, then dropped. Every figure is now BF16. The
supporting MI355X numbers below are still FP16, measured on the older driver (endnote [a]).

## Rules

- **Host:** the MI355X node, on the updated driver and firmware of endnote [c] (amdgpu 6.19.14, power
  management firmware 04.86.18.00). Work in `projects/benchmarking/mre`.
- **Data type:** BF16 A, B and C, with FP32 accumulation. Reads, the empty kernel and other non-GEMM
  controls stay as they are.
- **Old results:** don't overwrite or rename any FP16 result. Write each job to a new directory
  ending `_bf16_dec<dd>` under `results/blog/` (or `results/stop/` for job 5), and give smoke runs
  their own directory.
- **Shared GPUs:** before each step, check the GPU is idle with `blog_common.py --idle <bdf>`, as
  `results/blog/logs/chain_blog1.sh` does. Don't run `amd-smi set` and don't cap any clock. No job
  here needs a cap, so skip the capped conditions in job 9.
- **Survive disconnects:** run each lane as a resumable chain script in tmux, following
  `chain_blog1.sh`: skip finished runs, log start, end and return code to a times file, and run the
  node loggers.
- **Report results as they come out,** including any that contradict the current text.

## Step 0: harness changes (no GPU)

Commit these changes before booking any GPU time.

1. **BF16 kernel specs** in `stop_common.KERNELS`, using `dtype="bfloat16"` (`timing_common/rotation.py`
   already honors it):
   - `gemm_pb_bf16`: 4096×4096×8192 with a 256×256 tile. Keep it identical to the groups of the same
     name in `blog_warm.py` and `blog_naive.py`.
   - `gemm_lp_bf16`: 2048×2048×8192 with a 256×256 tile.
   - `skinny64_bf16`: 64×65536×8192 with a 64×256 tile.
2. **Add the BF16 names to each script's kernel list:**

   | Script | Change |
   |---|---|
   | `blog_fills.py` | groups `gemm_pb_bf16`, `gemm_lp_bf16`, `skinny64_bf16` with `FILL_CONDS`. Every fill must be generated in BF16; drop `randn_bf16` |
   | `blog_dobench.py` | add `skinny64_bf16` and `gemm_pb_bf16` to the `GROUPS` tuple |
   | `blog_profiler.py` | add `gemm_pb_bf16` and `gemm_lp_bf16` to `KERNELS`; keep `read64` |
   | `blog_cgflip.py` | a BF16 copy of shape `m512` (512×32768×8192, 256×256 tile), e.g. `cgflip_m512_bf16` |
   | `blog_parts.py` | `gemm_pb_bf16`, including the extra `do_bench` process per GPU |
   | `stop_startstate.py` | `gemm_pb_bf16=(300.0, 3)`; make the hot-start heater `gemm_pb_bf16` too |
   | `blog_naive.py` | a `skinny64_bf16` group (`overrides=dict(dtype="bfloat16")`). In `loop_n`, size its loop from the FP16 `skinny64` graph time, which is fine for sizing a memory-bound loop |
   | `mre_alloc.py` | a `--dtype` option, keeping its 4096×4096×7168 GEMM with a 128×128 tile |

3. **Hard-coded FP16.** Take the dtype from the spec instead of `torch.float16` in two places:
   - `blog_gemmgap.py:106-107`; add `gemm_pb_bf16` and `gemm_lp_bf16` targets.
   - `blog_clock_accuracy.py:145-146`; add BF16 kernel names to `CONDS`.
4. **Output paths.** Redirect any fixed output path, such as `blog_gemmgap.OUT` and
   `blog_clock_accuracy.OUT`, with `--out`. An old JSON in a reused directory makes a job skip.
5. **Smoke test.** Run each changed script once with `--scale 0.05` (or `--smoke`) into `/tmp`.

## Step 1: preflight (GPU `0000:95:00.0`, about 10 min)

For `gemm_pb_bf16`, `gemm_lp_bf16` and `skinny64_bf16`:
- **Data types:** check the actual A, B and C dtypes, and that the disassembly has BF16 MFMA
  instructions (`v_mfma_f32_*_bf16`).
- **Correctness:** compare the first launch against FP32 matmul.
- **Power limit:** run each solo for 120 s and record the time at the power limit, excluding the
  first 2 s.

**Stop and report if `gemm_pb_bf16` is below 95%** (it was 98% in Figure 1), or if `gemm_lp_bf16` is
at the limit more than about 10% of the time. The post's below-limit contrast depends on it.

## Step 2: the jobs, in three GPU lanes plus one whole-node slot

The BDF-to-index mapping used on December 15 was index 7 for `0000:95:00.0`, 5 for `0000:85:00.0`
and 2 for `0000:65:00.0`. Verify it before starting, because the run JSONs record the BDF.

| Job | Lane, GPU | Command (after Step 0) | Replaces in `README.md` (FP16 value now) | Time |
|---|---|---|---|---|
| 1 Fills | A `95` | `blog_fills.py --groups gemm_pb_bf16,gemm_lp_bf16,skinny64_bf16 --out results/blog/fills_bf16_dec<dd>` | Part 3 inputs: zeros 20% less at 2,182 vs 1,589 MHz; below-limit 3.1%; large-input skinny ≤ 0.41%; `trig_float` within 0.83% | ~25 min |
| 2 `do_bench` flush | A `95` | `blog_dobench.py --groups skinny64_bf16,gemm_pb_bf16 --full --out results/blog/dobench_bf16_dec<dd>` | Part 2 flush: +21% / +0.9% / +0.5%; one set within 0.3% | ~30 min |
| 3 Profiler | A `95` | `blog_profiler.py` on `gemm_pb_bf16,gemm_lp_bf16,read64`, `--out results/blog/profiler_bf16_dec<dd>` | Table 3 and the 41–78 µs idle | ~25 min |
| 4 Clock accuracy | A `95` | `blog_clock_accuracy.py --bdf 0000:95:00.0 --smi --only overhead,<BF16 pb_randn, pb_zeros, lp_randn, pb_gaps, pb_neighbour> --out …` (no caps) | Part 3 check: within 2% alone, up to 44% high with gaps or neighbors | ~15 min |
| 5 Settling | B `85` | `stop_startstate.py --kernels gemm_pb_bf16 --out results/stop/startstate_bf16_dec<dd>` (3 cold, 3 hot0, 3 hot60) | Part 3: about 1% drift, 33 s cycle, 0.34% (two windows), 0.87% (25 s + 5 s); Table 4's last column; also the ceiling (job 10) | ~2 h |
| 6 `.cg` reversal | C `65` | `blog_cgflip.py --groups m512_bf16 --full --out results/blog/cgflip_bf16_dec<dd>` | Part 2: `.cg` +3.2% with rotation, −6.4% under `do_bench` | ~40 min |
| 7 Bursts | C `65`, then B `85` | `blog_gemmgap.py --target gemm_pb_bf16` and `--target gemm_lp_bf16`, `--out gemmgap_bf16_dec<dd>`; repeat `gemm_pb_bf16` on `85` after job 5 | Boost section: bursts 3–8% less time | ~20 min |
| 8 Allocation | C `65` | `mre_alloc.py --dtype bfloat16`, two processes | Part 2: up to 1.65% between sets, 0.2% over 8 copies | ~10 min |
| 9 Table 6 row | A `95`, last | `blog_naive.py --groups skinny64_bf16 --out results/blog/naive10_bf16_skinny` with ten processes per method, the Figure 1 protocol | Table 6, large-input skinny GEMM: 21% more / 7% less | ~1.8 h |
| 10 Eight GPUs | **whole node** | `blog_parts.py --gpus 0,1,2,3,4,5,6,7` with `gemm_pb_bf16`, `--out results/blog/parts_bf16_dec<dd>` | Repeatable section: 2.2% across GPUs, 4.2% with `do_bench` | ~20 min |

**Wall clock:** about 3.5 h with the three lanes in parallel. Lane A takes about 3.3 h, lane B about
2.2 h and lane C about 1.2 h. Job 10 needs all eight GPUs at once, so **ask before starting it**.

**If time runs short,** drop jobs 9 and 10 first. Their claims (Table 6's large-input row and the
eight-GPU sentence) can be cut from the post.

## Step 3: analysis (CPU)

- **Summaries:** `--summary` for each job.
- **Settling (job 5):** run `../mres/start_state.py --src startstate_bf16_dec<dd>`. It gives:
  - the 25 s + 5 s worst case (was 0.87%);
  - per-state offsets for 0.5 s + 2 s (was up to 1.4% from cold);
  - per-state offsets for 2 s discarded + 10 s measured (was 0.13% hot0, 0.6–0.9% hot60);
  - the first-minute drift and the ~33 s cycle, on its plots.
- **Two-window rule from cold (was 0.34%):** run `stop_sim.py`'s drift rule (2 windows, 0.25%, 33 s
  blocks) on the job 5 cold runs. Add a `--src` option if needed; it reads `results/stop/long` today.
- **Ceiling:** run `../mres/roofline_clock.py` on the job 5 cold runs, again via a `--src` option. BF16
  has the same dense peak per clock as FP16, 2,517 TFLOPS at 2,400 MHz. Confirm this against the
  published MI355X figure before quoting it.

## What to return

1. One table per job: the claim, the FP16 value, the BF16 value, the uncertainty, the result path and
   the BDF.
2. The preflight power-limit residency for each kernel.
3. Anything that changes a conclusion. For example: zeros no longer give a large speedup, the flush
   penalty disappears in BF16, or the `.cg` ranking no longer reverses.
4. Skipped jobs and why.

We then update `claims.md`, the text and the endnotes. Every GEMM result moves from [a] to [c], and
[a] keeps only the non-GEMM results.

## Already covered, no run needed

- **Qwen3 comparison:** the isolated power-bound GEMM's time at the power limit (97.8–98.4%) comes from
  the ten Figure 1 reference runs in `results/blog/naive10_bf16`. Already in `README.md`.
- **Reference repeatability:** uses Figure 1's CV (0.05%).
- **MI455X:** all supporting jobs are BF16 (`gfx12-gluon-tutorials/.../results/blog_bf16/nonboost/a1/`).
  The post uses only the fabric-clock result.
- **Non-GEMM results in [a]:** the empty kernel, launch cost, graph overhead, trace floor, cache size,
  first-read penalty, driver pause and idle share don't depend on the GEMM data type.
