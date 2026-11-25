# Row-stride padding on gfx950: findings and work to do

Context: AITER a16w16 GEMM 4096 x 4096 x 8192 fp16 (tiles 128x128 and 256x256), MI350X, and
earlier MI355X. All scripts are in `mre/`, results in `mre/results/mi350x/`. The long-form
write-up is `cache_rotating_buffers.md`, section "Tiles and row-stride padding", subsection
"On MI350X, timed cleanly". Environment and gotchas are in `HANDOVER.md`.

## Environment notes
- Old machine: physical GPUs 6 and 7 (amd-smi 6 = HIP 6, amd-smi 7 = HIP 4). Check the mapping on
  the new machine.
- Don't lock clocks for timing: a 1,300 MHz cap runs at about 0.81 of the cap and is 11% slower,
  and it hides power-mediated effects (`power_clock.md`).
- `rocprofv3 --pmc` resets L2 and serializes dispatches, so use it for counts, not time.
- The ATT decoder is in `.../_rocm_sdk_devel/lib` (env `ROCPROF_ATT_LIBRARY_PATH`). Delete raw
  traces after summarizing (disk).
- The TA counter group allows only 2 counters per pass. AITER needs K >= 256.
- Pads for `pad_lock.py` and `pad_counters.py` are in elements (bytes = 2 x elements). Pads for
  `set_stride.py` and `strided_read.py --l2` are in bytes.
- Triton kernels compile different loads for a tensor whose storage is over 2 GiB (global instead
  of buffer loads). Keep every benchmark tensor in its own allocation (`alloc_read.py`, part F).

## Established findings

### Baseline
- K = 8192 fp16 makes the row stride 16,384 B = 2^14: a multiple of every power of two up to
  16 KiB. "Unpadded" in the results means "power-of-two stride".
- L2 lines and requests (TCP to L2, L2 to HBM) are 128 B. HBM bytes stay at 1.01 x the data size
  for every pad, so padding brings no extra memory traffic.

### Misaligned strides (not a multiple of 128 B)
- Each row straddles two lines. 128x128: +16 B 1.37x, +32 and +96 B 1.32 to 1.35x, +64 and
  +192 B 1.21 to 1.22x.

### Aligned strides (multiples of 128 B), 128x128 (`pad_lock.py`, `results/mi350x/pad_fine/`)
- Unpadded is uniquely the fastest. Every padded stride from +128 B to +4 KiB costs at least
  1.9 to 3%.
- Spikes:
  - +128 B: 1.078
  - +512 B: 1.060
  - +1 KiB, +2,304 B, +4 KiB: 1.047 to 1.049
  - +3,072 B and +3,712 B: 1.038 to 1.039
  - +1,536 B, +2,816 B, +3,584 B: 1.033 to 1.034
- Repeat spread is 0.1 to 0.6 us.
- It is the stride, not the unused columns: a contiguous GEMM with K = 8192 + pad costs the same
  per K as the padded one (`pad_lock.py --contig`).
- Tile dependence: 256x256 is flat except +64 B (1.029).

### Where the cost is
- **ATT** (`att_pad.py`, mean of 8 CUs), 128x128:

  | Pad | Time spent issuing `buffer_load ... lds` (share of wave cycles) | CU span |
  |---|---|---|
  | 0 | 29% | 1.00 |
  | +64 B | 45% | 1.33 |
  | +128 B | 38% | 1.16 |
  | +256 B | 31% | 1.04 |
  | +512 B | 37% | 1.15 |

  - Waiting on `vmcnt` stays at 1 to 2%, so the cost is load-path throughput, not latency.
  - 256x256 spends 9% issuing loads (15% at +64 B).
  - MFMA utilization: 63.6% (128x128) against 89.1% (256x256).
  - Per FLOP, 128x128 issues 2x the global loads, 2x the LDS reads and 4x the barriers.
- **Counters over all 33 strides** (`pad_counters.py`, `pad_counters_fine_a|b`):
  - Flat: L2 requests, hits and misses (within 0.3%) and L2 tag stalls. TCP-to-L2 latency is
    2 to 10% *lower*.
  - Correlations with time:

    | Counter | Correlation |
    |---|---|
    | Kernel cycles | 0.82 |
    | TA stalled by TC (TCP) | 0.75 to 0.81 |
    | TD stalled by TC | 0.76 |
    | TCP pending stalls | 0.71 |
    | MFMA busy | -0.81 |

  - UTCL1 misses rise 1.4 to 2.5x with any pad but don't follow the spikes.
  - Conclusion: the aligned-stride cost is inside the CU's vector memory path (TA, TCP, TD), not
    in L2 or HBM.

### L2 channel hash (fitted from a probe map, 0 mismatches over 527 offsets)
- The channel changes every 256 B. Each address bit XORs a fixed vector into the channel:

  | Bits | Vectors |
  |---|---|
  | 7 | 0 |
  | 8, 9, 10 | 1, 2, 4 |
  | 11 | 15 |
  | 12 to 18 | 1, 2, 4, 1, 2, 4, 15 |
  | 19 to 21 | 0 |
  | 22 to 25 | 1, 2, 4, 15 |
  | 26 to 28 | 0 |
  | 29, 30 | 1, 1 |

- XCDs 2, 3, 6 and 7 additionally XOR the channel with 8.
- At +128 B (stride 2^14 + 2^7), the bit 8-10 and bit 15-17 terms cancel, so consecutive rows
  alternate between 2 channels. Per K step, the busiest and idlest channel pairs see 1.97x and
  0.31x the mean.
- Per-dispatch counter totals hide this, because the K step rotates the busy channels. It has to
  be measured with 1- or 16-step K-slice dispatches (`pad_xcd_channels.py`).

### Plain reads, no MFMA (`strided_read.py`)
- **HBM-bound 1 GiB walk**, time relative to unpadded:

  | Pad | Time |
  |---|---|
  | +128 B | 1.175 (the channel pairing above) |
  | +64, +256, +384, +512, +1024 B | 0.98 |
  | +16 B | 4.1 (Triton doesn't vectorize; artefact) |

- **L2-resident walk** (`--l2`: 2,048 programs share 1,024 rows, 128 rows x 2 KiB x 8 reps):
  - Unpadded: 28.2 TB/s. Every pad is 1 to 4% slower (the same floor as the GEMM).
  - Spikes at different strides from the GEMM: +128 and +256 B (1.24 to 1.26), +2,176 B (1.18),
    +384 B and +1,792 B (1.06 to 1.07). +512 B is only 1.016.
- Interpretation: the floor follows the stride, but which strides spike depends on the kernel's
  access pattern (load shape, and A and B placement).

### Set and placement dependence (`set_stride.py`, 8-set ring, kernel-trace time per set)
- Separate allocations and arbitrary base offsets:
  - Pad 0, +512 B and +1 KiB: max/min over sets <= 1.009.
  - +128 B: 1.016 to 1.031. Which sets are slow changes between allocations.
- Pad 0 at base offsets 256 B, 4 KiB, 64 KiB, 1 MiB, 1 MiB + 512 B, 3 MiB and 7 MiB is not slower.
  So base alignment doesn't matter for a 2^14 stride, and the floor is not 2 MiB fragment
  straddling.
  - Why: with a 2^14 stride, the base only XORs a constant into every row's channel (a
    relabelling). With a padded stride, the base's low bits carry into i x pad, which changes
    which rows collide.
- Shifting B against A in 256 B steps (`--layouts wshift`), reproduced over 2 reps:
  - +128 B: 327.9 us at shift 0 down to 316.5 us (3.7%).
  - +512 B: 317.3 us at shift 0 (the worst) against 311 to 315 us otherwise.
  - Pad 0: flat (0.7%).
- Implication for rotating buffers: padded tensors can vary a few percent between sets.
  - If slots are carved from one buffer, the next slot's offset depends on the sizes before it,
    including C's M x N.
  - Separate PyTorch allocations of 2 MiB-multiple sizes are probably 2 MiB-aligned (not yet
    verified).

### Answer to "is padding only an issue when MFMA efficiency is poor?"
- Mostly, for the GEMM: 256x256 hides almost everything; 128x128 (load-issue-bound, 29% of wave
  cycles) exposes it.
- Not only that: +128 B costs 17.5% in an HBM-bound read and 24% in an L2-bound read with no
  MFMA. Any load-bound kernel pays.
- "Don't pad" is not the conclusion. On this kernel, a 16 KiB stride beat every stride from 16 to
  20 KiB, including 1 KiB-aligned ones such as 17 KiB. Whether every power of two is best is
  untested.

## TODO

1. **Is the power-of-two stride special, or just 16 KiB?** Run `stride_sweep.py` (written, not yet
   run):

   ```bash
   HIP_VISIBLE_DEVICES=6 python stride_sweep.py --k 4096
   HIP_VISIBLE_DEVICES=7 python stride_sweep.py --k 8192 --strides 16384,24576,32768,33280
   ```

   - K is fixed (identical work) and only the stride changes, over:
     8 KiB, 8 KiB + 512, 9, 10, 12, 12 KiB + 512, 14, 16, 16 KiB + 128, 16 KiB + 512, 17, 18, 20,
     24, 24 KiB + 512, 32, 32 KiB + 512 and 33 KiB.
   - Tiles 128x128 and 256x256, 4 rotating sets, graph timing, strides shuffled, 2 rounds.
   - It also records each allocation's base alignment.
2. **The same stride set for the L2-resident read.** `strided_read.py --l2` reads only the first
   2 KiB of each row, so the stride is free. Add a `--strides` option.
3. **Done (replaces the alignment check and the carved-buffer test): `alloc_read.py`.** A GEMM-like
   read (no MFMA, 3 tile variants) at the 16 KiB and +128 B controls and the tuned strides
   (K 7168, 1536, 4224, 35840), every tensor placed at a chosen address. Results in
   `mre/results/mi355x/alloc_read/summary.md` (MI355X, about 5 minutes):
   - **Storage over 2 GiB changes the compiled code.** Triton on AMD compiles `tl.load` to buffer
     loads only when the tensor's storage is at most 2^31 - 1 bytes
     (`HIPBackend.get_tensor_specialization`); a view of a bigger buffer gets global loads. At the
     same addresses that moves the read by -7.9% to +22.3% depending on the variant (+0.1% for
     256x256), so a ring carved from one big buffer can reorder tuning results.
   - **torch allocations start on 2 MiB boundaries or coarser**; separate allocations of the
     production shape (what `bench.py` does) are the reference. Fresh rings of them agree within
     0.41% at the real strides; empty_cache, reuse of a freed block and random 256-byte offsets
     all stay within 0.5% there.
   - **The address matters only at the controls** (16 KiB: 1.2 to 1.6%; +128 B: 2 to 2.6%, from
     B's offset past a 2 MiB boundary and the A-to-B distance) and, by 1.2% between allocations,
     at K 1536; not at K 7168, 4224 or 35840. The pattern follows the virtual address (a second
     process reproduces it, r 0.95 to 1.00).
   - **Tuning:** on one ring of 8 separate allocations, placement moves a comparison between
     configurations by at most 0.33% at the real strides; treat smaller differences as ties.
   - Next: the same harness with the GEMMs (AITER, v9, v31) instead of `tile_read`.
4. **Done: see item 3.**
5. **Done in part: where the padding cost is** (MI355X; `tagram_model.py`, `pad_any_k.py`,
   `gather_probe.py`, results under `mre/results/mi355x/`).
   - **Load pattern:** one warp instruction of AITER's Gluon kernel loads 8 rows x one 128 B line,
     the rows 4 apart (128x128) or 16 apart (256x256); BLOCK_K = 64.
   - **Tag RAMs:** with an external tag-RAM model (kept outside this repo), only the
     16 KiB unpadded stride spreads those 8 lines evenly over the 4 tag RAMs; every other stride,
     unpadded K 7168, 4224 and 1536 included, does not. That matches the one uniquely fast stride and
     the 2-3% floor of every padded K 8192 stride. It does not rank the other strides (best
     two-feature fit with the L2 channel hash: r = 0.73).
   - **The cost is extra cycles in the CU's load path.** The clock rises with padding while the cycles
     rise more (K 8192 +128 B: time 1.119, cycles 1.264). Over all K, time follows "TCP stalls TA
     address" (r = 0.97), TA busy (0.96) and TCP pending stall (0.95); without K 8192, r = 0.65-0.73.
     Per-bank tag-RAM traffic is even and tag-conflict stalls are 0 everywhere.
   - **Chosen address sets** (gather probe, GEMM load shape, L2-resident):
     - 8 lines of an instruction on 4, 2 or 1 L2 channels: +12%, +26%, +32%;
     - all 8 on one tag RAM: +14%; 3 or 4 on one: nothing;
     - pages, and A against B tag RAMs: nothing.
     - The probe ranks 16 KiB and +128 B like the GEMM, but not the other strides (+128 B on K 7168
       is +23% in the probe, -1% in the GEMM). So channel concentration costs a load-bound read, but
       the GEMM's per-stride ranking is not explained by addresses alone.
   - **A against B:** at K 8192, padding B costs more than padding A (+128 B: B 9.4%, A 5.9%, both
     12.3%). At K 1536, padding B alone gives most of the gain (2.4% of 3.0%), so pre-padded weights
     would capture it. Tiles 128x256 and 256x128 are sensitive at K 8192 +128 B (11%, 7%).
   - Open: the per-stride ranking away from 16 KiB. Next candidates: the LDS side of
     `buffer_load ... lds` (the probe loads to registers), and ATT of the load issue per stride.
6. **Translation: open.** UTCL1 misses track time at r = 0.73 without K 8192 but move the wrong way at
   K 1536 (0.11-0.55x with padding). Counters absent on this stack: TA multicycled coalescing,
   TCP bank conflicts, TCP unaligned, TCC_EVICT.

Note: `tagram_model.py` and `gather_probe.py` need a tag-RAM hash definition that is not part of this
repo (see `tagram_model.py`).
7. **Update `cache_rotating_buffers.md`** with the results of 1 to 4. Revise the "Which set it
   lands on" bullet and the rotating-buffer rule: if tensors are padded, randomize or record the
   A-to-B placement.

## Reproducing (from `mre/`)

```bash
python pad_lock.py --out results/mi350x/pad_fine --tiles 128x128 --pads 0,64,128,...,2048
python pad_lock.py --contig --tiles 128x128 --pads 0,16,128,256,512     # contiguous K + pad
python pad_counters.py --out results/mi350x/pad_counters_fine_a --tiles 128x128 --pads 0,128,...
python att_pad.py --cus 0,1,2,3,4,5,6,7                                  # ATT, raw traces deleted
python pad_xcd_channels.py --ks 8192,1024,256                            # per-XCD L2 channels
python strided_read.py --time --map --counts --fit --l2 --out results/mi350x/strided_read
python set_stride.py --out results/mi350x/set_stride --layouts separate,offsets
python set_stride.py --out results/mi350x/set_stride_wshift --layouts wshift --pads 0,128,512
python stride_sweep.py --k 4096                                          # TODO 1
HIP_VISIBLE_DEVICES=0 python alloc_read.py --out results/mi355x/alloc_read   # allocation rules (~5 min)
python tagram_model.py --out results/mi355x/tagram_model                    # address-hash model (no GPU)
HIP_VISIBLE_DEVICES=0 python pad_any_k.py --pmc --time --ab --out results/mi355x/pad_any_k   # ~15 min
HIP_VISIBLE_DEVICES=0 python gather_probe.py --out results/mi355x/gather_probe   # chosen address sets (~1 min)
HIP_VISIBLE_DEVICES=0 python onebuf.py --out results/mi355x/onebuf               # 8 sets in one buffer (~2 min)
HIP_VISIBLE_DEVICES=0 python warm_c.py --out results/mi355x/warm_c               # warm C + victims (~10 min)
HIP_VISIBLE_DEVICES=0 python warm_c.py --pmc --out results/mi355x/warm_c         # cycles under --pmc
HIP_VISIBLE_DEVICES=0 python warm_c.py --limits --out results/mi355x/warm_c      # firmware limiters
```
