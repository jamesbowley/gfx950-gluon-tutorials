# What wakes a GPU from deep idle

Ours: HIP 2 (0000:65:00.0), holding a context and idle. Other: HIP 7 (0000:95:00.0, amd-smi 5). Wake: the clock of ours (mean of XCDs, 1 ms) rising above 2000 MHz within 3 s of the trigger; each trigger starts from deep idle.

| trigger | runs | woke | latency after the trigger starts (ms) | trigger took (s) |
|---|---|---|---|---|
| none | 2 | 0 | NaN, NaN | 0.00, 0.00 |
| import | 2 | 0 | NaN, NaN | 0.97, 0.98 |
| hip_init | 2 | 2 | 1002, 1046 | 1.33, 1.39 |
| rocr_init | 2 | 2 | 1034, 1010 | 1.35, 1.32 |
| load | 2 | 1 | 6815, NaN | 5.67, 5.40 |
| smi_one | 2 | 0 | NaN, NaN | 0.25, 0.27 |
| smi_all | 2 | 0 | NaN, NaN | 0.23, 0.21 |
| exit | 1 | 1 | 153 | 0.35 |

## Wakes outside the triggers (6)

With the KFD processes (any user) that appeared or disappeared within 1 s.

- 42.50 s: disappear 1276033 at +0.50 s; disappear 1275713 at +0.61 s
- 42.51 s: disappear 1276033 at +0.50 s; disappear 1275713 at +0.61 s
- 42.69 s: disappear 1276033 at +0.32 s; disappear 1275713 at +0.43 s
- 42.69 s: disappear 1276033 at +0.31 s; disappear 1275713 at +0.43 s
- 42.77 s: disappear 1276033 at +0.24 s; disappear 1275713 at +0.35 s
- 42.78 s: disappear 1276033 at +0.23 s; disappear 1275713 at +0.34 s
