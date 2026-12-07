# Light loads for the filled gaps (last 0.75 s of each 1.5 s segment, after 5 s of gemm_pb)

| load | tiles (of 256 CUs) | socket W | clock MHz | limiter | us per dispatch |
|---|---|---|---|---|---|
| heat | 256 | 1401 | 1647 | 1.00 | 186.2 |
| light256 | 16 | 498 | 2394 | 0.00 | 139.2 |
| light512 | 32 | 631 | 2396 | 0.00 | 136.1 |
| light768 | 48 | 749 | 2392 | 0.00 | 136.4 |
| light1024 | 64 | 825 | 2311 | 0.00 | 138.2 |
| light1536 | 96 | 1009 | 2208 | 0.00 | 142.9 |
| light2048 | 128 | 1147 | 2108 | 0.00 | 149.3 |
| light2560 | 160 | 1341 | 2056 | 0.28 | 153.0 |
| light3072 | 192 | 1396 | 1915 | 0.90 | 162.3 |
