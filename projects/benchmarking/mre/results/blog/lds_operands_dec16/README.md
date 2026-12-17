# LDS reads and MFMA operands on MI355X

**December 16, 2026.** Removing the reads and changing the operand values can
both raise the compute clock. The original stripped kernel does not explicitly
zero its operands. A cap reduces the frequency difference; it does not restore
the data or isolate the cost of LDS.

## Controls

The [timing sweep](summary.md) uses the same AITER Gluon BF16 4096×4096×8192
GEMM and 256×256 tile as [the prior ablation](../strip_bf16_dec15/summary.md).
PCI `0000:65:00.0`, 1,400 W, default 2,400 MHz ceiling, PyTorch 2.13.0+rocm7.14.0,
Triton 3.9.0, AITER checkout `6350d6f0ca`. Both processes passed the warm-up
test (110 and 120 seconds). Each used 32 rotating sets, 32 calls per replay,
four paired rounds of shuffled 5 s blocks, excluding the first second. Use the
slowest XCD clock and the paired contrasts at the end of each run. Intervals
are paired 95% Student t half-widths across four rounds, not across devices.

- **Hold the inputs and results fixed.** Each operand matrix repeats a random
  16×64 panel. Both versions initialize all 128 loop source VGPRs from the
  prologue. The disassembly differs by 64 static `ds_read_b128` deletions in
  the hot loop. Outputs matched exactly on all 32 sets. Removing the reads
  raised the clock by 64.1 ± 7.2 MHz and reduced time by 4.03 ± 0.24%
  (177.75 → 170.58 µs). Both ran near 1,400 W. This includes changes in
  dependencies and register writes; it is specific to these periodic inputs.
- **Hold the stripped loop fixed.** With random-normal input buffers, the
  setup either passes the first operands through or zeros them. Disassembly
  differs only in the 128 AND masks before the loop. Zeros raised the clock
  by 443 ± 4 MHz and lowered socket power by 362 ± 2 W. A second seed and
  process gave +441 ± 6 MHz and −362 ± 3 W. Both reuse values across iterations.
- **Test nonfinite values.** A separate matched pair differs only in the
  exponent bits of 90 OR masks. Forcing quiet NaNs in 90/128 registers raised
  the clock by 215 ± 4 MHz and lowered power by 58 ± 5 W relative to the
  finite control. This is a synthetic pattern, not a reconstruction.

## What did the original stripped loop use?

`no_lds` deletes 128 static operand reads: 16 before the loop, 64 inside and
48 after it. The 32 epilogue reads remain. Unlike the seeded controls it does
not initialize the loop's MFMA sources (v40–v167). The loop never writes them.
`loop_no_lds` alone retains a prologue that defines only 64 of these registers.

In an **untimed** probe, each graph runs 31 copies of one predecessor and
one instrumented kernel. At loop exit it counts BF16 classes across 16,777,216
operand slots, not weighted by MFMA uses. No raw register values are saved.
Each predecessor was tested eight times per process. A calibration with equal
parts negative zero, subnormal, finite normal and infinity recovered 25% each.

After a full GEMM, the `no_lds` probe saw normal finite values. After 31
`no_lds` launches it saw **no zeros** but 70.3%, 70.3% and 92.2% nonfinite
values in [process 1](probe/classes.json), [process 2](probe/classes_seed1.json)
and [process 3](probe/classes_special.json). The contents are not guaranteed.
These snapshots are not measurements inside the timed windows.

The original ablation, the periodic control and the explicit operand controls
are different experiments. Their clock changes cannot be added or subtracted
to apportion the original speedup. The earlier 1,800 MHz cap compared the
original uncontrolled ablation to the full kernel, not the periodic pair.

Reproduce with [blog_lds_operands.py](../../../blog_lds_operands.py) and
[the ISA transformations](../../../timing_common/ablate.py). The probe and
seeding code reject other compiled kernel hashes. Repeat `--probe` with
`--seed 1 --suffix _seed1` and `--seed 2 --suffix _special` for the other seeds.
