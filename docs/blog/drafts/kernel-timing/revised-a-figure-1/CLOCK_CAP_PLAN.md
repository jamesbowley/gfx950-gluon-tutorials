# Clock caps: what the post should say, and what is left to check

**Status, December 16.** Decisions from the December 15–16 review of the clock-cap section, with the
measurements behind them. Runs: `projects/benchmarking/mre/results/blog/*_dec15/`, each with uncapped,
`_sclk2080` and `_sclk1800` runs side by side (`run_capped.sh <label>` repeats a capped set).

## Decisions

1. **Remove the section on gains a cap hides** (post-ReLU and zero-padding inputs, masked MoE padding,
   the masked ragged-M GEMM). Readers do not tune their inputs; the MoE kernel's BF16 experts are not
   how Kimi K3 is deployed; and nobody tunes an M = 1100 GEMM.
2. **"When not to cap" is about tuning.** Tuning under a cap picks different configs, which are
   slower when they run uncapped. Mechanism: configs that do more work per cycle also draw more power;
   uncapped, the power limit takes back part of their advantage, and a cap hides that.
3. **Input data belongs in the input-data section, not the cap section.** Say plainly that results on
   the real workload's data differ from random normal. Measured on MI355X: the Nemotron-H down
   projections (whose input is a squared ReLU's output) take 3 to 12% less time on post-ReLU² inputs
   than on random normal, and BF16 takes about 5% less time than FP16 on the same values (3 of 4 shapes;
   the fourth needs a repeat).
4. **A cap is a ceiling, not a held clock.** Under one cap, configs settled 10 to 20% apart while far
   below the power limit, and some ran faster under the 1,800 MHz cap than under 2,080 MHz. Ablations
   still cap, but must read the achieved clock and scale over the remaining gap.

## Tuning examples measured (MI355X, BF16, random-normal inputs)

| Shape | Kernel | Uncapped winner | Capped winner | Capped winner, uncapped |
|---|---|---|---|---|
| Llama-3-8B QKV, M 4096 x N 6144 x K 4096 | AITER Gluon a16w16 tiles | 256x256 | 256x128 at both caps (4.1–4.2% faster capped) | 6.1% slower |
| Llama-3-70B QKV, M 2048 x N 10240 x K 8192 | AITER Gluon tiles | tie | 256x128 by 6.1–6.6% at both caps | tie |
| Llama-3-405B QKV, M 1024 x N 18432 x K 16384 | AITER Gluon tiles | 256x256 | 256x128 by 3.1–3.2% at both caps | 1.7% slower |
| Llama-3-70B down, M 4096 x N 8192 x K 28672 | AITER Triton a16w16, 41 configs | 256x256, K64, 2 stages | 2,080 cap: K32, 3 stages; 1,800 cap: same as uncapped | 5.6% slower (2,080 only) |
| Qwen3-14B down, M 4096 x N 5120 x K 17408 | AITER Triton, 41 configs | waves_per_eu 1 | 1,800 cap: 32x32 MFMA variant | 3.9% slower (1,800 only) |

The Llama-3-8B QKV case is the most robust: it flips at both caps, by the largest uncapped margin, and
AITER's own tile picker (`pick_gemm_tile`) already chooses the 256x128 tile for it.

## Candidate lead example: tile and padding fill on DeepSeek V4's split LM head

M x 64640 x 4096 (BF16, M = 320, 352, 384: decode batches AITER tunes), AITER's Gluon a16w16 kernel,
{256x256, 128x256} x {clamp (shipped: padded rows copy the last real row), mask (padded rows
zero-filled)}; outputs bitwise identical. `blog_pad_tiles.py`, `results/blog/pad_tiles_dec16/`
(uncapped and caps of 1,500, 1,650, 1,700, 1,750, 1,800 and 2,080 MHz), figure
`results/blog/pad_tiles_dec16/clock_vs_winner_v2.png`.

- Power-limited (no cap, 1,800 and 2,080 MHz caps): 256x256 with masking wins at all three M
  (4.6 to 5.6% faster than shipped; tied with masked 128x256 at M = 320).
- Any cap that binds (1,750 MHz or below; every config held at 1,200 to 1,465 MHz): 128x256 wins by
  6 to 12%, and masking looks worth only 1.8 to 4.7%.
- The 256x256 lines fall with clock almost in proportion (compute-limited, a quarter or more of the
  rows padding at M = 384); the 128x256 lines flatten above ~1,400 MHz (memory). They cross at about
  1,560 to 1,600 MHz. The power limit puts each config on the high side uncapped; a binding cap
  moves all of them to the low side.
- Caps are switches here: 1,800 MHz and above did not bind; no run landed between 1,465 and 1,580 MHz.
- The cycles estimate (time x clock) predicted the shipped kernel would win at a held clock; it loses
  by 10%. Do not use cycles measured at different clocks to predict a capped ranking.

## To do

- [ ] **How are AITER performance results normally reported?** Preliminary: AITER's GEMM benchmark
      (`op_tests/op_benchmarks/triton/bench_gemm_a16w16.py`, via `generate_gemm_a16w16_inputs` in
      `op_tests/triton_tests/gemm/basic/test_gemm_a16w16.py`) fills both inputs with `torch.randn`,
      whatever the GEMM's place in a model. Check the tuning scripts that produce the
      `configs/gfx950/.../*.json` files: input data, timer, warm-up, clock state, and whether a GEMM
      whose real activations are post-activation outputs is reported on random data.
- [ ] **Up-to-date model shapes for the tuning example, in our harness first.** AITER ships tuned
      BF16 GEMM tables for these models (`aiter/configs/model_configs/kimik3_bf16_tuned_gemm.csv`,
      `dsv4_bf16_tuned_gemm.csv`, `dsv41_bf16_tuned_gemm.csv`; gfx950 and gfx1250 rows). Shapes
      identified so far (N x K): Kimi K3 latent input projection 6016 x 7168 (router 896, routed
      latent 3584, shared gate/up 1536), routed latent 3584 x 7168, router 896 x 7168; DeepSeek V4
      LM head 129280 x 4096 (64640 x 4096 split two ways). Large tuned shapes not yet mapped to a
      layer: K3 20480 x 7168, 7168 x 35840, 8448 x 7168; V4 2048 x 7168, 1024 x 7168.
      Step 1: screen them uncapped in our harness (`blog_triton_sweep.py`: the Triton neighbourhood of
      AITER's pick plus `torch.matmul`), using elapsed cycles to flag likely flips. Step 2: run the
      promising shapes at both caps. Step 3, later and separately: run the same shapes through AITER's
      own tuner, and report how it behaves as a comment on what a real framework does, not mixed with
      our numbers.
- [ ] **Confirm the tuning flips with a repeat** (one process per condition, `--full`), since capped
      clocks wander by config.
- [ ] **Repeat the Nemotron-H-56B M = 8192 input-data run**: its FP16 result and one clock reading look
      wrong.
