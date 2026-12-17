# do_bench's slow mode on the 62 MiB read: allocation and flush (MI355X)

In the known-change test (blog_naive.py --known-change) some fresh processes timed the 62 MiB read 20 to 50%
slower than others with do_bench and do_bench_proton, while methods without a flush did not. Per process here:
BUFFERS separately allocated read buffers of each size, all alive at once. In shuffled order, each buffer is timed
REPS times with triton.testing.do_bench as shipped (zero: its 256 MiB cache.zero_() before every call) and with
that flush replaced by a 512 MiB read (read; blog_dobench.flush_as). Each call's mean, median, min and max are
recorded with the read buffer's address and the address of the scratch buffer do_bench allocates.

## Process 0 (0000:e5:00.0)

| size | flush | median us | slow calls | buffers slow every time | buffers slow sometimes | mean us per buffer |
|---|---|---|---|---|---|---|
| 62 MiB | zero | 20.13 | 3/48 | 0/12 | 3/12 | 20.6 17.8 19.8 18.2 19.0 20.1 19.8 20.5 20.4 18.9 22.1 21.7 |
| 62 MiB | read | 14.68 | 0/48 | 0/12 | 0/12 | 14.7 14.7 14.7 14.7 14.7 14.7 14.7 14.6 14.7 14.7 14.7 14.7 |
| 64 MiB | zero | 20.03 | 8/48 | 0/12 | 5/12 | 18.5 19.9 20.6 18.9 20.6 22.6 19.2 20.0 19.2 19.3 20.8 20.9 |
| 64 MiB | read | 14.89 | 0/48 | 0/12 | 0/12 | 14.9 14.9 14.9 14.9 14.9 14.9 14.9 14.9 14.9 14.9 14.9 14.9 |

Scratch buffer addresses seen: 0x7f81b5c00000

## Process 1 (0000:e5:00.0)

| size | flush | median us | slow calls | buffers slow every time | buffers slow sometimes | mean us per buffer |
|---|---|---|---|---|---|---|
| 62 MiB | zero | 20.51 | 1/48 | 0/12 | 1/12 | 21.5 20.6 20.2 21.3 17.9 19.3 20.5 20.0 18.4 21.1 21.1 21.7 |
| 62 MiB | read | 14.68 | 0/48 | 0/12 | 0/12 | 14.7 14.7 14.6 14.7 14.7 14.7 14.7 14.6 14.7 14.7 14.7 14.7 |
| 64 MiB | zero | 19.85 | 5/48 | 0/12 | 5/12 | 20.0 21.9 20.2 19.0 21.2 18.2 18.7 18.9 19.4 20.8 20.0 19.8 |
| 64 MiB | read | 14.92 | 0/48 | 0/12 | 0/12 | 14.9 14.9 14.9 14.9 14.9 15.0 14.9 14.9 14.9 14.9 14.9 14.9 |

Scratch buffer addresses seen: 0x7fce8ac00000

## Process 2 (0000:e5:00.0)

| size | flush | median us | slow calls | buffers slow every time | buffers slow sometimes | mean us per buffer |
|---|---|---|---|---|---|---|
| 62 MiB | zero | 20.36 | 5/48 | 0/12 | 5/12 | 19.2 21.0 19.6 20.3 21.0 20.4 18.9 19.5 20.8 19.1 19.8 20.0 |
| 62 MiB | read | 14.69 | 0/48 | 0/12 | 0/12 | 14.7 14.7 14.7 14.7 14.7 14.7 14.6 14.7 14.8 14.8 14.7 14.7 |
| 64 MiB | zero | 20.85 | 3/48 | 0/12 | 3/12 | 21.1 19.3 20.6 20.0 20.4 19.8 19.1 20.9 22.8 21.6 20.7 21.2 |
| 64 MiB | read | 14.91 | 0/48 | 0/12 | 0/12 | 15.0 15.0 14.9 14.9 14.9 14.9 14.9 14.9 15.0 14.9 14.9 14.8 |

Scratch buffer addresses seen: 0x7fa03bc00000

## Process 3 (0000:e5:00.0)

| size | flush | median us | slow calls | buffers slow every time | buffers slow sometimes | mean us per buffer |
|---|---|---|---|---|---|---|
| 62 MiB | zero | 19.92 | 4/48 | 0/12 | 4/12 | 19.6 19.7 19.7 19.1 20.9 20.3 21.4 18.4 18.7 20.8 20.9 17.4 |
| 62 MiB | read | 14.61 | 0/48 | 0/12 | 0/12 | 14.6 14.6 14.6 14.6 14.6 14.6 14.6 14.7 14.6 14.6 14.6 14.6 |
| 64 MiB | zero | 18.99 | 9/48 | 0/12 | 8/12 | 20.3 18.2 20.5 21.2 19.2 20.5 17.0 17.4 20.9 17.8 19.9 19.8 |
| 64 MiB | read | 14.84 | 0/48 | 0/12 | 0/12 | 14.8 14.8 15.1 14.8 14.9 14.8 14.9 14.8 14.8 14.8 14.9 14.8 |

Scratch buffer addresses seen: 0x7fa31ea00000

