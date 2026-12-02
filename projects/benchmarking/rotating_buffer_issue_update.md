# Kernel benchmarking on MI355X: update on sizing the rotating buffer

This revises point 4 of the recipe in the previous update (ceil(256 MiB / set size) + 2 sets). Measuring how much other traffic it takes to clear the Infinity Cache showed that 256 MiB is not enough, and that how a tensor is accessed changes how much it counts.

**0. In general, measure the reuse distance for your GPU and use it as the rotating buffer size for each tensor.** The reuse distance is how much other data has to pass through the cache before none of a tensor's data is left. It is not the same as the cache size: on MI355X the Infinity Cache holds 256 MiB, but the reuse distance is 512 MiB (point 1). Giving each tensor enough copies that the reuse distance passes between two uses of the same copy works without knowing how the kernel accesses its data. There are two caveats. First, some cache modifiers can still leave data served from cache beyond it, such as `.cg` loads in L2 (point 4). Second, small tensors need very large numbers of copies: at 512 MiB, a 1 MiB tensor needs 513 and a 4 KiB tensor over 130,000. Each copy is another launch in the rotation, so the counts have to be capped (we used 2048, which fully rotates tensors from about 257 KiB). A capped tensor can save at most its own size of HBM traffic per launch, but a small tensor that every workgroup reads can stay in cache and matter more to the time than its size suggests.

**1. Size the rotating buffer to 512 MiB, not 256 MiB.** Data read once per launch is evicted soon after 256 MiB of other traffic passes through the Infinity Cache (fully gone by 288 to 304 MiB). Data that is re-read within a launch, for example GEMM tiles re-read by workgroups on other XCDs, lasts much longer. It stayed fully cached across 352 MiB of other traffic and partly cached up to 504 MiB. Nothing was left at 512 MiB in any case. The rule is N = ceil(512 / D) + 1 sets, where D is the bytes per launch that install in the cache. This guarantees (N - 1) x D >= 512 MiB between two uses of any line, even in the worst access order.

**2. Non-temporal tensors don't displace anything.** `.cg` loads and `.cs` stores install nothing in the Infinity Cache, so they must not count towards D. For example, in a skinny GEMM with A (1 MiB) and C (8 MiB) using default accesses and B (1 GiB) read with `.cg`, a footprint rule sees 1 GiB per launch and doesn't rotate at all, but only 9 MiB actually installs, so A and C stay cached. There are two ways to handle this. Either rotate each tensor separately with 512 MiB of its own copies, which works when the cache modifiers are not known in advance (tuning), or record which tensors are temporal and compute D from those only. The caveat is that this is arch specific: on gfx950, non-temporal `.cg` means hit-evict in the LLC (a miss is not installed), which may not hold on other architectures.

**3. Other jobs on the node and running amd-smi pause the GPU and empty L2 on MI35xX.** Any process that opens /dev/kfd, such as `amd-smi list` or another job starting or exiting on any GPU of the node, preempts running work on every busy GPU for about 0.75 ms, and that work resumes with an empty L2. This has a minimal effect on averaged execution time but shows up when analyzing a single run. See https://github.com/ROCm/rocm-systems/issues/17073

**4. Streaming data through L2 with `.cg` still serves from cache up to 2 GiB.** `.cg` loads skip the Infinity Cache, but about 10 MiB per launch stays in L2. A 64 MiB `.cg` read with no rotation serves 15.5% of its traffic from cache. Rotating it, the reuse falls roughly as one over the number of copies: 6.7% at 2 copies, 1.0% at 512 MiB, 0.3% at 1 GiB, and none only at 2 GiB.

**Conclusion.** The rotating buffer is hard to size. If the benchmark only runs a few iterations, like aiter, it is easy: use one set per iteration. For long runs a rule is needed, and a single rule may not work for every cache modifier. In addition, a fully cold rotation is not representative of real workloads, where the activations would likely already be in the LLC as the output of the previous kernel.

<details>
<summary>Experiment details</summary>

### Probe and filler

Each visit reads a 64 MiB probe P times (one launch per read), then W MiB of filler. The filler is either streaming (a new window every visit, never reused, standing in for data used once) or reused (the same window every visit, read F times, standing in for the rest of the rotation). Between two uses of a probe line the cache sees 64 + W MiB of other data, which we call the gap. Each point starts with a 1 GiB flush, runs 0.5 s of untimed warm-up, then measures HBM bytes for 1 s with the GPU firmware counter. The filler's own HBM cost is subtracted, so the result is the fraction of the probe that missed the Infinity Cache. Every case was run in 3 processes on 2 GPUs.

| case | fully cached up to (MiB) | fully gone from (MiB) |
|---|---|---|
| probe read once, streaming filler | 264 | 304 |
| probe read twice, streaming filler | 352 | 512 |
| probe read once, filler read once | 256 | 288 |
| probe read twice, filler read once | 256 | 512 |
| streaming filler with default stores | 264 | 304 |
| streaming filler with `.cg` loads or `.cs` stores | 1024 | not reached |

![Probe miss fraction against the gap](fig1_rotation_gap.png)

### Realistic test on the chosen kernels

We measured how much of each kernel's HBM traffic stays served from cache under each rotation rule (nothing is timed).

- `gemm_pb`: AITER a16w16, 4096 x 4096 x 8192, A 64, B 64, C 32 MiB, default accesses.
- `skinny64_nt`: AITER a16w16, M 64, N 65536, K 8192, A 1 MiB and C 8 MiB default, B 1 GiB read with `.cg`.
- `read64`: a 64 MiB read with `.cg` loads and a 4 KiB output.

The rules compared:

- hipBLASLt: whole sets, N = ceil(512 / D) with D all bytes.
- LRU: whole sets, N = ceil(256 / D) + 1.
- Hints known: installing tensors share N with (N - 1) x D_installing >= 512 MiB, and each `.cg` tensor gets 2 GiB of its own copies.
- Hints not known: every tensor gets 512 MiB of its own copies, rounded up to a power of two and capped at 2048.

| kernel | no rotation | hipBLASLt | LRU | hints known | hints not known |
|---|---|---|---|---|---|
| `gemm_pb` | 83.3% | cold | cold | cold | cold |
| `skinny64_nt` | 0.2% | 0.2% | 0.2% | cold | cold |
| `read64` with `.cg` | 15.5% | 1.4% | 2.4% | cold | 1.5% |

The square GEMM is cold under every rule. The skinny GEMM stays partly cached under both whole-set rules because they count the `.cg` tensor B towards D. Only the `.cg` read needs 2 GiB of copies to be fully cold. The hints-not-known rule leaves 1.5% there because it also rotates the 4 KiB output, and default stores to fresh lines make more of the `.cg` data stay in L2.

![Rotation rules on the test kernels](fig2_rotation_rules.png)

</details>
