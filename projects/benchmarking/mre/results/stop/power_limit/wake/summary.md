# What wakes a GPU from deep idle

Ours: HIP 2 (0000:65:00.0), holding a context and idle. Other: HIP 7 (0000:95:00.0, amd-smi 5). Wake: the clock of ours (mean of XCDs, 1 ms) rising above 1000 MHz within 3 s of the trigger; each trigger starts from deep idle.

| trigger | runs | woke | latency after the trigger starts (ms) | trigger took (s) |
|---|---|---|---|---|
| none | 2 | 0 | NaN, NaN | 0.00, 0.00 |
| import | 2 | 0 | NaN, NaN | 0.99, 0.99 |
| hip_init | 2 | 2 | 1257, 1319 | 1.39, 1.48 |
| rocr_init | 2 | 2 | 1426, 1311 | 1.49, 1.36 |
| load | 2 | 0 | NaN, NaN | 4.90, 4.89 |
| smi_one | 2 | 0 | NaN, NaN | 0.23, 0.27 |
| smi_all | 2 | 0 | NaN, NaN | 0.25, 0.30 |
| exit | 1 | 1 | 147 | 0.33 |

## Wakes outside the triggers (0)

With the KFD processes (any user) that appeared or disappeared within 1 s.

