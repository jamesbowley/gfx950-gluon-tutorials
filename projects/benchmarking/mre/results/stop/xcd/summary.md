# Which XCD each workgroup runs on (E1)

Probe: HW_REG_XCC_ID per program. 'first': the XCD of program 0; 'round robin': every program i on XCD (i + first) mod 8.

| process | GPU | when | grid | XCD of program 0 | round robin | XCDs used |
|---|---|---|---|---|---|---|
| p0_bf5 | 0000:f5:00.0 | start, direct | 256 | 0 | True | 8 |
| p0_bf5 | 0000:f5:00.0 | start, direct | 256 | 0 | True | 8 |
| p0_bf5 | 0000:f5:00.0 | start, direct | 1 | 0 | True | 1 |
| p0_bf5 | 0000:f5:00.0 | start, direct | 256 | 0 | True | 8 |
| p0_bf5 | 0000:f5:00.0 | start, direct | 7 | 0 | True | 7 |
| p0_bf5 | 0000:f5:00.0 | start, direct | 256 | 0 | True | 8 |
| p0_bf5 | 0000:f5:00.0 | start, direct | 1024 | 0 | True | 8 |
| p0_bf5 | 0000:f5:00.0 | start, direct | 256 | 0 | True | 8 |
| p0_bf5 | 0000:f5:00.0 | start, stream | 256 | 0 | True | 8 |
| p0_bf5 | 0000:f5:00.0 | start, graph | 256 | 6 | True | 8 |
| p0_bf5 | 0000:f5:00.0 | start, direct | 256 | 6 | True | 8 |
| p0_bf5 | 0000:f5:00.0 | start, graph | 256 | 6 | True | 8 |
| p1_bf5 | 0000:f5:00.0 | start, direct | 256 | 0 | True | 8 |
| p1_bf5 | 0000:f5:00.0 | start, direct | 256 | 0 | True | 8 |
| p1_bf5 | 0000:f5:00.0 | start, direct | 1 | 0 | True | 1 |
| p1_bf5 | 0000:f5:00.0 | start, direct | 256 | 0 | True | 8 |
| p1_bf5 | 0000:f5:00.0 | start, direct | 7 | 0 | True | 7 |
| p1_bf5 | 0000:f5:00.0 | start, direct | 256 | 0 | True | 8 |
| p1_bf5 | 0000:f5:00.0 | start, direct | 1024 | 0 | True | 8 |
| p1_bf5 | 0000:f5:00.0 | start, direct | 256 | 0 | True | 8 |
| p1_bf5 | 0000:f5:00.0 | start, stream | 256 | 0 | True | 8 |
| p1_bf5 | 0000:f5:00.0 | start, graph | 256 | 6 | True | 8 |
| p1_bf5 | 0000:f5:00.0 | start, direct | 256 | 6 | True | 8 |
| p1_bf5 | 0000:f5:00.0 | start, graph | 256 | 6 | True | 8 |
| p1_bf5 | 0000:f5:00.0 | after gemm_pb build, direct | 256 | 6 | True | 8 |
| p1_bf5 | 0000:f5:00.0 | after gemm_pb build, stream | 256 | 0 | True | 8 |
| p1_bf5 | 0000:f5:00.0 | after gemm_pb build, graph | 256 | 5 | True | 8 |
| p1_bf5 | 0000:f5:00.0 | after a gemm_pb graph replay, direct | 256 | 5 | True | 8 |
| p1_bf5 | 0000:f5:00.0 | graph [probe, 24 gemm_pb, probe] replay 0: first probe | 256 | 5 | True | 8 |
| p1_bf5 | 0000:f5:00.0 | graph [probe, 24 gemm_pb, probe] replay 0: last probe | 256 | 5 | True | 8 |
| p1_bf5 | 0000:f5:00.0 | graph [probe, 24 gemm_pb, probe] replay 1: first probe | 256 | 5 | True | 8 |
| p1_bf5 | 0000:f5:00.0 | graph [probe, 24 gemm_pb, probe] replay 1: last probe | 256 | 5 | True | 8 |
| p1_bf5 | 0000:f5:00.0 | graph [probe, 24 gemm_pb, probe] replay 2: first probe | 256 | 5 | True | 8 |
| p1_bf5 | 0000:f5:00.0 | graph [probe, 24 gemm_pb, probe] replay 2: last probe | 256 | 5 | True | 8 |
| p1_bf5 | 0000:f5:00.0 | graph [probe, 24 gemm_pb, probe] replay 3: first probe | 256 | 5 | True | 8 |
| p1_bf5 | 0000:f5:00.0 | graph [probe, 24 gemm_pb, probe] replay 3: last probe | 256 | 5 | True | 8 |
| p1_bf5 | 0000:f5:00.0 | graph [probe, 24 gemm_pb, probe] replay 4: first probe | 256 | 5 | True | 8 |
| p1_bf5 | 0000:f5:00.0 | graph [probe, 24 gemm_pb, probe] replay 4: last probe | 256 | 5 | True | 8 |
| p2_bf5 | 0000:f5:00.0 | start, direct | 256 | 0 | True | 8 |
| p2_bf5 | 0000:f5:00.0 | start, direct | 256 | 0 | True | 8 |
| p2_bf5 | 0000:f5:00.0 | start, direct | 1 | 0 | True | 1 |
| p2_bf5 | 0000:f5:00.0 | start, direct | 256 | 0 | True | 8 |
| p2_bf5 | 0000:f5:00.0 | start, direct | 7 | 0 | True | 7 |
| p2_bf5 | 0000:f5:00.0 | start, direct | 256 | 0 | True | 8 |
| p2_bf5 | 0000:f5:00.0 | start, direct | 1024 | 0 | True | 8 |
| p2_bf5 | 0000:f5:00.0 | start, direct | 256 | 0 | True | 8 |
| p2_bf5 | 0000:f5:00.0 | start, stream | 256 | 0 | True | 8 |
| p2_bf5 | 0000:f5:00.0 | start, graph | 256 | 6 | True | 8 |
| p2_bf5 | 0000:f5:00.0 | start, direct | 256 | 6 | True | 8 |
| p2_bf5 | 0000:f5:00.0 | start, graph | 256 | 6 | True | 8 |
| p3_bf5 | 0000:f5:00.0 | start, direct | 256 | 0 | True | 8 |
| p3_bf5 | 0000:f5:00.0 | start, direct | 256 | 0 | True | 8 |
| p3_bf5 | 0000:f5:00.0 | start, direct | 1 | 0 | True | 1 |
| p3_bf5 | 0000:f5:00.0 | start, direct | 256 | 0 | True | 8 |
| p3_bf5 | 0000:f5:00.0 | start, direct | 7 | 0 | True | 7 |
| p3_bf5 | 0000:f5:00.0 | start, direct | 256 | 0 | True | 8 |
| p3_bf5 | 0000:f5:00.0 | start, direct | 1024 | 0 | True | 8 |
| p3_bf5 | 0000:f5:00.0 | start, direct | 256 | 0 | True | 8 |
| p3_bf5 | 0000:f5:00.0 | start, stream | 256 | 0 | True | 8 |
| p3_bf5 | 0000:f5:00.0 | start, graph | 256 | 6 | True | 8 |
| p3_bf5 | 0000:f5:00.0 | start, direct | 256 | 6 | True | 8 |
| p3_bf5 | 0000:f5:00.0 | start, graph | 256 | 6 | True | 8 |
| p3_bf5 | 0000:f5:00.0 | after gemm_pb build, direct | 256 | 6 | True | 8 |
| p3_bf5 | 0000:f5:00.0 | after gemm_pb build, stream | 256 | 0 | True | 8 |
| p3_bf5 | 0000:f5:00.0 | after gemm_pb build, graph | 256 | 5 | True | 8 |
| p3_bf5 | 0000:f5:00.0 | after a gemm_pb graph replay, direct | 256 | 5 | True | 8 |
| p3_bf5 | 0000:f5:00.0 | graph [probe, 24 gemm_pb, probe] replay 0: first probe | 256 | 5 | True | 8 |
| p3_bf5 | 0000:f5:00.0 | graph [probe, 24 gemm_pb, probe] replay 0: last probe | 256 | 5 | True | 8 |
| p3_bf5 | 0000:f5:00.0 | graph [probe, 24 gemm_pb, probe] replay 1: first probe | 256 | 5 | True | 8 |
| p3_bf5 | 0000:f5:00.0 | graph [probe, 24 gemm_pb, probe] replay 1: last probe | 256 | 5 | True | 8 |
| p3_bf5 | 0000:f5:00.0 | graph [probe, 24 gemm_pb, probe] replay 2: first probe | 256 | 5 | True | 8 |
| p3_bf5 | 0000:f5:00.0 | graph [probe, 24 gemm_pb, probe] replay 2: last probe | 256 | 5 | True | 8 |
| p3_bf5 | 0000:f5:00.0 | graph [probe, 24 gemm_pb, probe] replay 3: first probe | 256 | 5 | True | 8 |
| p3_bf5 | 0000:f5:00.0 | graph [probe, 24 gemm_pb, probe] replay 3: last probe | 256 | 5 | True | 8 |
| p3_bf5 | 0000:f5:00.0 | graph [probe, 24 gemm_pb, probe] replay 4: first probe | 256 | 5 | True | 8 |
| p3_bf5 | 0000:f5:00.0 | graph [probe, 24 gemm_pb, probe] replay 4: last probe | 256 | 5 | True | 8 |
| p4_bf5 | 0000:f5:00.0 | start, direct | 256 | 0 | True | 8 |
| p4_bf5 | 0000:f5:00.0 | start, direct | 256 | 0 | True | 8 |
| p4_bf5 | 0000:f5:00.0 | start, direct | 1 | 0 | True | 1 |
| p4_bf5 | 0000:f5:00.0 | start, direct | 256 | 0 | True | 8 |
| p4_bf5 | 0000:f5:00.0 | start, direct | 7 | 0 | True | 7 |
| p4_bf5 | 0000:f5:00.0 | start, direct | 256 | 0 | True | 8 |
| p4_bf5 | 0000:f5:00.0 | start, direct | 1024 | 0 | True | 8 |
| p4_bf5 | 0000:f5:00.0 | start, direct | 256 | 0 | True | 8 |
| p4_bf5 | 0000:f5:00.0 | start, stream | 256 | 0 | True | 8 |
| p4_bf5 | 0000:f5:00.0 | start, graph | 256 | 6 | True | 8 |
| p4_bf5 | 0000:f5:00.0 | start, direct | 256 | 6 | True | 8 |
| p4_bf5 | 0000:f5:00.0 | start, graph | 256 | 6 | True | 8 |
| p5_bf5 | 0000:f5:00.0 | start, direct | 256 | 0 | True | 8 |
| p5_bf5 | 0000:f5:00.0 | start, direct | 256 | 0 | True | 8 |
| p5_bf5 | 0000:f5:00.0 | start, direct | 1 | 0 | True | 1 |
| p5_bf5 | 0000:f5:00.0 | start, direct | 256 | 0 | True | 8 |
| p5_bf5 | 0000:f5:00.0 | start, direct | 7 | 0 | True | 7 |
| p5_bf5 | 0000:f5:00.0 | start, direct | 256 | 0 | True | 8 |
| p5_bf5 | 0000:f5:00.0 | start, direct | 1024 | 0 | True | 8 |
| p5_bf5 | 0000:f5:00.0 | start, direct | 256 | 0 | True | 8 |
| p5_bf5 | 0000:f5:00.0 | start, stream | 256 | 0 | True | 8 |
| p5_bf5 | 0000:f5:00.0 | start, graph | 256 | 6 | True | 8 |
| p5_bf5 | 0000:f5:00.0 | start, direct | 256 | 6 | True | 8 |
| p5_bf5 | 0000:f5:00.0 | start, graph | 256 | 6 | True | 8 |
| p5_bf5 | 0000:f5:00.0 | after gemm_pb build, direct | 256 | 6 | True | 8 |
| p5_bf5 | 0000:f5:00.0 | after gemm_pb build, stream | 256 | 0 | True | 8 |
| p5_bf5 | 0000:f5:00.0 | after gemm_pb build, graph | 256 | 5 | True | 8 |
| p5_bf5 | 0000:f5:00.0 | after a gemm_pb graph replay, direct | 256 | 5 | True | 8 |
| p5_bf5 | 0000:f5:00.0 | graph [probe, 24 gemm_pb, probe] replay 0: first probe | 256 | 5 | True | 8 |
| p5_bf5 | 0000:f5:00.0 | graph [probe, 24 gemm_pb, probe] replay 0: last probe | 256 | 5 | True | 8 |
| p5_bf5 | 0000:f5:00.0 | graph [probe, 24 gemm_pb, probe] replay 1: first probe | 256 | 5 | True | 8 |
| p5_bf5 | 0000:f5:00.0 | graph [probe, 24 gemm_pb, probe] replay 1: last probe | 256 | 5 | True | 8 |
| p5_bf5 | 0000:f5:00.0 | graph [probe, 24 gemm_pb, probe] replay 2: first probe | 256 | 5 | True | 8 |
| p5_bf5 | 0000:f5:00.0 | graph [probe, 24 gemm_pb, probe] replay 2: last probe | 256 | 5 | True | 8 |
| p5_bf5 | 0000:f5:00.0 | graph [probe, 24 gemm_pb, probe] replay 3: first probe | 256 | 5 | True | 8 |
| p5_bf5 | 0000:f5:00.0 | graph [probe, 24 gemm_pb, probe] replay 3: last probe | 256 | 5 | True | 8 |
| p5_bf5 | 0000:f5:00.0 | graph [probe, 24 gemm_pb, probe] replay 4: first probe | 256 | 5 | True | 8 |
| p5_bf5 | 0000:f5:00.0 | graph [probe, 24 gemm_pb, probe] replay 4: last probe | 256 | 5 | True | 8 |
