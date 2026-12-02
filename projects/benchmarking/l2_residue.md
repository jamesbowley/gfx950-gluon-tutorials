# Data that stays in L2 when a buffer is read again

A rotation sized for the Infinity Cache ([infinity_cache_gap.md](infinity_cache_gap.md)) still
left a read with `.cg` loads 16% cached when its tensor wasn't rotated. This page isolates that
effect: one buffer read again and again, with nothing else running, for each load hint.

**In short:**
- **With `.cg` loads, about 10 MiB of every read comes from L2, at every buffer size from 16 MiB
  to 1 GiB.** It can't come from HBM, by the counter, and it can't come from the Infinity Cache,
  which doesn't install `.cg` misses. It is in each XCD's own L2: when a chunk returns to its XCD
  only every second or every eighth read, the reuse falls to about 40% and 10%.
- **Default, `.ca` and `.cv` loads behave identically,** and their reuse is all in the Infinity
  Cache: everything cached up to 256 MiB, 1 MiB at 384 MiB, none from 512 MiB, whatever the XCD.
  Their L2 can't hold a buffer larger than itself that is read in a cycle, as expected of LRU.
- **The stream policy keeps the data once it is there, but doesn't explain how it gets there.** If
  every `.cg` miss went in at the eviction end of its L2 set, the next `.cg` miss to that set would
  evict it, and a buffer larger than L2 would get no reuse, as with LRU. About 1.3 MiB per XCD is
  reused at every size up to 1 GiB, so some `.cg` lines must end up above the eviction end. There
  they stay: a `.cg` hit doesn't move them, and later `.cg` misses only replace the line at the
  eviction end. How they get above it is not established; the earlier study's candidate is several
  misses to one L2 set in flight at once.

## The experiment

`mres/mre_l2_residue.py`. One buffer of S MiB (8 to 1024), read in full by every launch, back to
back, with no filler and no rotation. Each launch has 1,024 workgroups (as the `read64` test
kernel), and workgroup p reads the 16 KiB chunks p + start, p + start + 1,024, and so on.

| hint | bits on gfx950 (Triton) | L2 | Infinity Cache |
|---|---|---|---|
| default, `.ca` | none | LRU | installs every miss |
| `.cg` | `nt sc0` | hit-stream, miss-stream | hit-evict: a miss is not installed |
| `.cv` | `sc0 sc1` | as the default on device memory | as the default |

(The policies are from the earlier study, [cache_rotating_buffers.md](cache_rotating_buffers.md),
"Other observations".)

**The XCD control.** Workgroups go round-robin over the 8 XCDs. Each XCD has its own 4 MiB L2;
the Infinity Cache is shared. The HBM counter alone can't tell an L2 hit from an Infinity Cache
hit, so the chunk-to-XCD mapping varies:
- **same XCD:** start 0 on every launch, so each chunk is read on the same XCD every time;
- **2 XCDs:** start alternates 0 and 1, so a chunk is on its XCD every second launch;
- **8 XCDs:** start cycles 0 to 7, so a chunk is on the same XCD once in 8 launches.

Reuse in the Infinity Cache doesn't depend on the mapping. Reuse in L2 can only come from the XCD
that read the chunk last, so it falls with the mapping.

Each point: a 1 GiB default-load flush, 0.5 s of warm-up, then 1 s of the firmware HBM counter, 2
repeats round-robin, the lowest kept. It ran with every GPU idle (checked for 2 minutes first), and
the repeats agree within 0.02 of S at every point. "From cache" is S - HBM per read.

## Results

![L2 residue](results/mi355x/l2_residue/fig1_l2_residue.png)

| S (MiB) | 8 | 16 | 32 | 64 | 128 | 256 | 384 | 512 | 1024 |
|---|---|---|---|---|---|---|---|---|---|
| default, `.ca`, `.cv` (any mapping) | 8.0 | 16.0 | 32.0 | 64.0 | 128.0 | 255.9 | 0.9 to 1.3 | 0.0 | 0.0 |
| `.cg`, same XCD | 8.0 | 9.8 | 8.2 | 8.1 | 9.9 | 10.8 | 11.1 | 11.0 | 10.7 |
| `.cg`, 2 XCDs | 2.9 | 3.3 | 3.1 | 3.5 | 4.4 | 4.9 | 5.0 | 5.0 | 4.9 |
| `.cg`, 8 XCDs | 0.3 | 0.5 | 0.6 | 0.7 | 0.9 | 1.0 | 1.0 | 1.0 | 1.0 |

(MiB per read served from cache. Full tables: `results/mi355x/l2_residue/logs/r0.log`.)

- **Default, `.ca` and `.cv` are the same to 0.1 MiB** at every size and mapping, so the bits
  `.cv` sets change nothing here. The mapping doesn't matter either, so their reuse is in the
  Infinity Cache. Up to 256 MiB the whole buffer is served from it; from 512 MiB none is, the
  cliff of data used uniformly.
- **`.cg` keeps 8 to 11 MiB per read on the same XCD, whatever the size.** At 1 GiB that is 1% of
  the read, at 64 MiB 13%, at 32 MiB (all of L2) only 26%. Only at 8 MiB (1 MiB per XCD) does the
  whole buffer stay.
- **The `.cg` reuse is in L2.** It falls to 38 to 45% of the same-XCD value when a chunk is on its
  XCD every second read, and to 7 to 10% when every eighth: the reuse comes from the XCD that read
  the chunk last. The Infinity Cache can't hold it, since it doesn't install `.cg` misses, and the
  default loads show no XCD dependence at all.
- **LRU doesn't keep it.** A buffer read in a cycle, larger than an LRU cache, never hits: the
  default-load reads above 32 MiB get nothing from L2 (all their reuse is the Infinity Cache's, and
  gone from 512 MiB).
- **Insertion at the eviction end alone wouldn't keep it either.** A `.cg` line put at the eviction
  end is the next `.cg` miss's victim in its set, long before the buffer comes round again. So
  some lines, about 1.3 MiB of each XCD's 4 MiB, must be placed higher; once there, `.cg` hits and
  misses never move them, and they are hit on every read. Which lines, and why, the HBM counter
  can't show. The earlier study saw the amount grow with the number of workgroups (from 0.2 to
  1.2 MiB with 16 to about 18 MiB with 4,096), which fits several misses to one set in flight at
  once.

## What it means for rotation

- **A tensor read with `.cg` keeps about 8 to 11 MiB in L2 per read unless it is rotated, at any
  size.** For a 64 MiB tensor that is 13% here and 16% in the `.cg` read of
  [infinity_cache_gap.md](infinity_cache_gap.md) (10.3 MiB per read in that run); for the skinny
  GEMM's 1 GiB B, under 0.1%.
- **Rotating the tensor spreads that residue over its copies.** Measured on the 64 MiB `.cg` read:
  1.0% left with 9 copies, 0.3% with 17, none with 33. Which XCD reads a chunk changes it too
  (1/8 with the 8-XCD mapping here), but a benchmark doesn't control that.
- **Default-hint traffic between launches clears it** (earlier study: a 64 MiB default read after
  every `.cg` dispatch gives 1.003), so only a kernel whose every load is non-temporal is
  affected.
- **The amount depends on how many reads are in flight.** The earlier study saw about 18 MiB per
  lap with 4,096 workgroups (`nt_residue.py`), and 0.2 to 1.2 MiB with 16 workgroups until an L2
  clear (`nt_buildup.py`). `--programs` repeats this experiment at another count.

## Reproducing

From `mres/`, on an idle node (another process's traffic adds to the device-wide counter):

```
HIP_VISIBLE_DEVICES=4 python mre_l2_residue.py --tag r0     # ~8 min: 10 sizes x 4 hints x 3 mappings x 2 repeats
HIP_VISIBLE_DEVICES=4 python mre_l2_residue.py --quick      # ~1.5 min: 4 sizes x default, .cg, .cv
python mre_l2_residue.py --plot                             # fig1_l2_residue.png
```

Results in `results/mi355x/l2_residue/`. Run on 2 Dec 2026, MI355X.
