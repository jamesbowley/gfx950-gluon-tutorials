# The noise of the measurement itself (stage 0)

A spin kernel of fixed duration (the 100 MHz clock), timed like a benchmark: graphs of about 4 ms, an event after every replay, 40 s per configuration. GPU: 0000:65:00.0.

| graph | replays | measured us per replay | spin us | overhead us per dispatch | replay SD % | robust SD % | replays > 1% off | their effect on the mean % | SD without them % | max |dev| % | SD of 1 s means % (independent) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 40 x 100 us, 4 replays queued | 9848 | 4042.93 | 4000 | 1.073 | 0.4822 | 0.0030 | 7 | +0.0128 | 0.0078 | 18.831 | 0.04133 (0.03068) |
| 1000 x 4 us, 4 replays queued | 8248 | 4842.43 | 4000 | 0.842 | 0.3515 | 0.0161 | 4 | +0.0077 | 0.0170 | 16.089 | 0.02392 (0.02443) |
| 40 x 100 us, 32 replays queued | 9875 | 4043.37 | 4000 | 1.084 | 0.3531 | 0.0044 | 4 | +0.0071 | 0.0073 | 18.035 | 0.02183 (0.02247) |
