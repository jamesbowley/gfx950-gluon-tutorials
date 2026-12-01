# The .cg residue against the number of programs and the load size

64 MiB reads, one load per program per step, ring of 1 or 9 buffers, 512 MiB default-hint flush after allocation, graph replays for 3 s. Missing: MiB per lap of the ring that did not come from HBM.

| loads | programs | bytes per load | 1 buffer: TB/s | HBM / D | missing MiB per lap | 9 buffers: TB/s | HBM / D | missing MiB per lap |
|---|---|---|---|---|---|---|---|---|
| .cg | 16 | 16 KiB | 0.69 | 0.5326 | 29.9 | 0.50 | 0.9485 | 29.6 |
| .cg | 64 | 16 KiB | 2.48 | 0.5348 | 29.8 | 1.86 | 0.9488 | 29.5 |
| .cg | 256 | 16 KiB | 6.33 | 0.5923 | 26.1 | 5.35 | 0.9606 | 22.7 |
| .cg | 1024 | 16 KiB | 7.83 | 0.6296 | 23.7 | 6.04 | 0.9680 | 18.4 |
| .cg | 4096 | 16 KiB | 8.17 | 0.6390 | 23.1 | 6.19 | 0.9698 | 17.4 |
| .cg | 16 | 4 KiB | 0.23 | 0.5413 | 29.4 | 0.16 | 0.9518 | 27.8 |
| .cg | 64 | 4 KiB | 0.91 | 0.5534 | 28.6 | 0.64 | 0.9519 | 27.7 |
| .cg | 256 | 4 KiB | 3.05 | 0.5645 | 27.9 | 2.34 | 0.9525 | 27.4 |
| .cg | 1024 | 4 KiB | 6.77 | 0.5876 | 26.4 | 5.61 | 0.9587 | 23.8 |
| .cg | 4096 | 4 KiB | 7.53 | 0.6224 | 24.2 | 5.84 | 0.9652 | 20.1 |
| default | 256 | 16 KiB | 6.42 | 0.0001 | 64.0 | 5.37 | 1.0006 | -0.3 |
| default | 4096 | 16 KiB | 6.50 | 0.0020 | 63.9 | 5.86 | 1.0023 | -1.3 |
