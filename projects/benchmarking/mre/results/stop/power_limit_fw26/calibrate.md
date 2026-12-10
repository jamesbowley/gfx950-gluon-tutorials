# Light loads for the filled gaps (last 0.75 s of each 1.5 s segment, after 5 s of gemm_pb)

| load | tiles (of 256 CUs) | socket W | clock MHz | limiter | us per dispatch |
|---|---|---|---|---|---|
| heat | 256 | 1339 | 1419 | 0.34 | 224.2 |
| light256 | 16 | 497 | 2394 | 0.00 | 141.1 |
| light512 | 32 | 626 | 2394 | 0.00 | 138.0 |
| light768 | 48 | 742 | 2393 | 0.00 | 138.6 |
| light1024 | 64 | 825 | 2313 | 0.00 | 139.5 |
| light1536 | 96 | 1003 | 2207 | 0.00 | 143.5 |
| light2048 | 128 | 1154 | 2115 | 0.00 | 149.3 |
| light2560 | 160 | 1329 | 2041 | 0.20 | 153.2 |
| light3072 | 192 | 1338 | 1852 | 0.35 | 171.5 |
