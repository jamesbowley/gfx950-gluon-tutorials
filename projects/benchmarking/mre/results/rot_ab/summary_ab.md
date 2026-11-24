# Same memory, 3 against 4 sets (4096x4096x8192 fp16, AITER 256x256)

Each process allocates 4 sets once and alternates 60 s windows over sets 0-2 and 0-3 after a 30 s warm-up. Per window: mean time per dispatch (outer event pair); PM values from 5 s into the window to its end.

- 3 sets: 188.49 +- 1.15 us over processes
- 4 sets: 188.87 +- 0.84 us over processes
- 4 sets minus 3 sets within a process: +0.204% +- 0.076% (se)
- window-to-window SD within a process and rotation: 0.072%

| process | 3 sets us | 4 sets us | 4 vs 3 | slowest XCD MHz (3 / 4) | HBM/D (3 / 4) | HBM W (3 / 4) | AID W (3 / 4) | XCD W (3 / 4) |
|---|---|---|---|---|---|---|---|---|
| rot_ab_r0 | 189.01 | 189.30 | +0.15% | 1580 / 1576 | 1.000 / 1.000 | 111.2 / 111.1 | 201.6 / 201.5 | 802 / 801 |
| rot_ab_r1 | 187.02 | 187.72 | +0.38% | 1593 / 1587 | 1.000 / 1.000 | 110.4 / 110.4 | 201.8 / 201.5 | 798 / 799 |
| rot_ab_r2 | 189.39 | 189.66 | +0.14% | 1576 / 1574 | 1.000 / 1.000 | 111.0 / 110.8 | 201.3 / 201.0 | 802 / 801 |
| rot_ab_r3 | 188.96 | 189.00 | +0.02% | 1578 / 1577 | 1.000 / 1.000 | 111.2 / 111.2 | 201.6 / 201.6 | 801 / 800 |
| rot_ab_r4 | 187.05 | 187.95 | +0.48% | 1592 / 1585 | 1.000 / 1.000 | 110.6 / 110.5 | 201.8 / 201.4 | 798 / 799 |
| rot_ab_r5 | 189.52 | 189.62 | +0.05% | 1574 / 1574 | 1.000 / 1.000 | 110.8 / 110.7 | 201.1 / 201.1 | 802 / 802 |
