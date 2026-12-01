# Sequences of 64 MiB reads: how much comes from cache

S: default-hint read of a scratch buffer (served from the Infinity Cache; refills L2). A, B, C: .cg reads of three buffers. a: default-hint read of buffer A. Each sequence repeated back to back for 3 s.

| sequence | MiB read, S excluded | MiB from HBM | MiB from cache | us per sequence |
|---|---|---|---|---|
| S | 0 | 0.0 | -0.0 | 10.6 |
| S A | 64 | 64.2 | -0.2 | 21.6 |
| S A A | 128 | 127.1 | 0.9 | 32.5 |
| S A A A | 192 | 189.6 | 2.4 | 43.4 |
| S A A A A A | 320 | 313.3 | 6.7 | 64.7 |
| S A B A | 192 | 192.0 | 0.0 | 43.5 |
| S A B C A | 256 | 256.3 | -0.3 | 54.6 |
| A | 64 | 40.9 | 23.1 | 8.3 |
| A B | 128 | 107.1 | 20.9 | 19.5 |
| S a | 64 | 0.1 | 63.9 | 21.1 |
| S A a | 128 | 64.2 | 63.8 | 32.7 |
| S a A A | 192 | 84.2 | 107.8 | 38.0 |
