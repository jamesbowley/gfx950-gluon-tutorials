# How a "discard D, then measure T" setting is scored, and why least MSE x time picks badly

A worked companion to stage 2b of [stopping_method.md](stopping_method.md). Every number is from the
`gemm_pb` start-state runs (`mres/results/start_state/`): 9 runs, 3 from each starting state.

- **cold:** idle until the socket stopped cooling;
- **hot0:** straight after 180 s of `gemm_pb`;
- **hot60:** the same, then 60 s idle.

The question is: what is the cheapest setting "discard the first D seconds, then average the next T
seconds" whose result is close enough to the kernel's steady value, whatever state the GPU started
in?

## 1. What one measurement's error is made of

Measure for T seconds after discarding D, and compare the result with the kernel's steady value.
The difference has three parts:

    error = bias + noise + run offset

| part | what it is | the same in every run? | what reduces it |
|---|---|---|---|
| **bias** | the warm-up: a cool chip clocks higher, so early windows are fast | yes, for runs that start the same way | a longer discard |
| **noise** | the random scatter of the window mean (the clock moving, the 33 s firmware cycle) | no | a longer window, or more runs |
| **run offset (Phi)** | each process settles at its own level, mostly from where its buffers landed in memory | constant within a run, different between runs | only more runs, each a new process |

The example below is the setting D = 25 s, T = 5 s: the mean time per dispatch from 25 s to 30 s.

## 2. Bias

**Step 1: each run's error.** For each run, compare the 25 to 30 s mean with that run's own late
level (the mean of its last 60 s), in %.

| start | run 1 | run 2 | run 3 | mean |
|---|---|---|---|---|
| cold | -0.312 | -0.370 | -0.445 | -0.376 |
| hot0 | -0.155 | -0.255 | +0.118 | -0.097 |
| hot60 | -0.309 | -0.316 | -0.441 | -0.355 |

**Step 2: why the bias is the mean of a row.** Each error is a repeatable part plus a random part.
The three cold runs are all near -0.38, but each is pushed a little up or down. The random parts
are sometimes positive and sometimes negative, so averaging the runs cancels most of them and
leaves the repeatable part. It's the same reason you would weigh yourself three times and take the
average. With 3 runs the cancelling isn't perfect: the mean can still be off by about
0.125 / sqrt(3) = 0.07%.

**Step 3: the reference shift.** A cold run's late level, after 300 s of load, is itself 0.19%
faster than a hot0 run's, after 480 s. This is the slow tail of the warm-up, and it passes a t test.
So against true steady, cold is at -0.376 - 0.192 = **-0.568%**.

**Step 4: the worst start.** The starting state isn't known, so the bias is the largest of the
three: **0.57%**.

## 3. Noise

**Step 1: how far each run sits from its own row's mean.**

| start | deviations | squares | sum |
|---|---|---|---|
| cold | +0.063, +0.006, -0.069 | 0.0040, 0.0000, 0.0048 | 0.0088 |
| hot0 | -0.057, -0.158, +0.215 | 0.0032, 0.0250, 0.0462 | 0.0744 |
| hot60 | +0.046, +0.039, -0.086 | 0.0021, 0.0015, 0.0074 | 0.0110 |
| all | | | **0.0942** |

Squaring stops the positive and negative deviations from cancelling. The three rows are pooled,
because the random part should be about the same size whatever the start, and pooling uses all
nine runs rather than three.

**Step 2: divide by the degrees of freedom, 6.** 0.0942 / 6 = 0.0157. This is the variance, the
average squared deviation.

Why 6 and not 9: each row's deviations are measured from a mean computed from those same three
numbers. That mean sits in the middle of them by construction:
- The deviations in a row always add to zero (+0.063 + 0.006 - 0.069 = 0). Once two are known, the
  third is fixed, so each row has 2 independent deviations, and three rows give 6.
- Deviations from a row's own mean are a little smaller than deviations from the true value,
  because the mean was pulled towards the data. Dividing by 6 instead of 9 makes up for it.
- An extreme case shows why: with one run per row every deviation would be 0, and dividing by 3
  would claim "no noise". Dividing by 3 - 3 = 0 correctly says "can't tell".

**Step 3: the square root, back to %.** sqrt(0.0157) = **0.125%**. This is the noise SD, the
typical size of the random part.

## 4. Phi

The same recipe, applied to each run's late level (the mean of its last 60 s, in us) instead of
its window error:

| start | late levels (us) | mean | deviations | squares | sum |
|---|---|---|---|---|---|
| cold | 188.998, 188.483, 188.808 | 188.763 | +0.235, -0.280, +0.045 | 0.0552, 0.0784, 0.0020 | 0.1356 |
| hot0 | 189.130, 189.101, 189.147 | 189.126 | +0.004, -0.025, +0.021 | 0.0000, 0.0006, 0.0004 | 0.0011 |
| hot60 | 188.983, 189.115, 188.998 | 189.032 | -0.049, +0.083, -0.034 | 0.0024, 0.0069, 0.0012 | 0.0105 |
| all | | | | | **0.1472** |

Then 0.1472 / 6 = 0.0245 us². Its square root is 0.157 us, which is 0.157 / 188.974 = **0.083%**
of the average late level.

What it means: even after a run has fully settled, a new process lands at its own level, typically
0.08% from another's. Within one run that offset never changes, so a run can't see it against its
own late level. It has to be added back.

Two notes on the calculation:
- **The rows are kept separate.** The cold runs as a group end 0.19% faster than the hot0 runs, and
  that difference is the reference shift, already counted in the bias. Taking deviations within
  each row keeps it from being counted twice.
- **Phi is a rough estimate.** With 6 degrees of freedom, its 95% range is about 0.05% to 0.18%.

## 5. The worst case

The noise and Phi are independent random parts, so they add as variances:

    SD = sqrt(noise² + Phi²) = sqrt(0.0157 + 0.0069) = 0.150%,    2 SD = 0.30%

    worst case = |bias| + 2 SD = 0.57 + 0.30 = 0.87%

The bias is a fixed shift, and the noise and Phi scatter around it. A run from a cold start lands
at -0.57% ± 0.30%. The scatter is roughly normal, and 2 SD covers about 95% of it, so one
measurement from the worst start is within 0.87% of steady about 95% of the time. That is the
number compared with the tolerance.

Some settings, from panel 3 of the figure below:

| setting | cost | bias | 2 SD | worst case | within 1%? |
|---|---|---|---|---|---|
| 0.5 s + 0.5 s | 1 s | 1.17% | 0.35% | 1.52% | no: still warming up |
| 7.5 s + 15 s | 22.5 s | 0.80% | 0.20% | 0.99% | just (the cheapest) |
| 25 s + 5 s | 30 s | 0.57% | 0.30% | 0.87% | yes, with margin |
| 60 s + 0.5 s | 60.5 s | 0.30% | 0.38% | 0.68% | yes, but over the 30 s cap |

**The setting is the cheapest D + T whose worst case is within the tolerance.** At 1%, bias takes
most of the budget. That is because bias is the expensive part: only a longer discard reduces it,
while noise drops after a few more seconds of measuring.

## 6. MSE: the same pieces, put together differently

    MSE = the mean of error² in each start, averaged over the starts

For 25 s + 5 s: cold 0.144, hot0 0.034, hot60 0.130, so MSE = 0.103 and RMS = sqrt(0.103) = 0.32%.

The mean of a square is the square of the mean plus the spread, so the MSE splits into the same two
parts:

| start | bias part | noise part | total |
|---|---|---|---|
| cold | 0.376² = 0.141 | 0.003 | 0.144 |
| hot0 | 0.097² = 0.009 | 0.025 | 0.034 |
| hot60 | 0.355² = 0.126 | 0.004 | 0.130 |
| mean | **0.092** | **0.010** | 0.103 |

    MSE        = average of bias² + noise²
    worst case = max |bias| + 2 sqrt(noise² + Phi²)

So the MSE does measure accuracy, and here 90% of it is bias. It differs from the worst case in
four ways:
1. **Average start against worst start.** The MSE averages the three starts, so hot0's small error
   pulls it down. The worst case takes the worst start, because you don't know which one you're in.
2. **How bias and noise combine.** The MSE adds bias and noise in quadrature, as if the bias were
   more scatter: sqrt(0.57² + 0.15²) = 0.59%, almost the bias alone. The worst case adds them
   directly, because the bias is a fixed shift and the scatter is around it: -0.57 ± 0.30 really
   does reach -0.87.
3. **Phi.** The MSE is measured against each run's own level, so it contains no Phi.
4. **A target.** The worst case is compared with a tolerance. The MSE is only used to rank settings.

So RMS 0.32% means "a typical run, averaged over the starts, is about 0.3% off". The worst case of
0.87% means "a run can be up to 0.87% off".

### A simple example of the first two differences

Round numbers close to the 25 s + 5 s setting:
- **bias by start:** cold -0.6%, hot0 -0.1%, hot60 -0.5%;
- **noise:** SD 0.15%, the same for every start.

**Averaging the starts: hot0's small error pulls the RMS down.** The MSE of one start is
bias² + noise²:

| start | bias² | noise² | MSE | RMS for that start |
|---|---|---|---|---|
| cold | 0.6² = 0.36 | 0.15² = 0.0225 | 0.3825 | 0.62% |
| hot0 | 0.1² = 0.01 | 0.0225 | 0.0325 | 0.18% |
| hot60 | 0.5² = 0.25 | 0.0225 | 0.2725 | 0.52% |
| **average** | | | **0.229** | **0.48%** |

The averaged RMS is 0.48%. But nobody measures from an "average start": a run starts cold, or hot,
or after a gap, and you don't know which.
- If you happen to be cold, your typical error is 0.62%, not 0.48%. The good start (hot0, 0.18%) is
  averaged in with the bad ones and makes the setting look better than it is for the start that
  matters.
- The average also depends on which starts were tested. Test five hot starts and one cold, and the
  RMS looks better still, though nothing about the setting has changed.

The worst case takes the worst start (cold, 0.6%) whatever else was tested.

**Quadrature: the bias and the noise added as if both were random.** Take only cold runs (bias
-0.6%, noise SD 0.15%), with noise values from typical to about 2 SD:

| run | bias | noise | error |
|---|---|---|---|
| 1 | -0.60 | +0.15 | -0.45 |
| 2 | -0.60 | 0.00 | -0.60 |
| 3 | -0.60 | -0.15 | -0.75 |
| 4 | -0.60 | +0.30 | -0.30 |
| 5 | -0.60 | -0.30 | **-0.90** |

There are two ways to summarise these runs:
- **Quadrature, as the RMS does:** sqrt(0.6² + 0.15²) = sqrt(0.36 + 0.0225) = 0.62%. This is the
  root of the mean of the squared errors, the "typical size" of an error (the five runs listed give
  0.64%).
- **Linear, as the worst case does:** 0.6 + 2 x 0.15 = **0.90%**, how far a run can be off. Run 5 is.

Quadrature shrinks the noise's contribution, because squaring makes the small piece tiny: 0.15² =
0.0225 next to 0.36. So adding the noise moves the total only from 0.60 to 0.62, as if the noise
barely mattered. But the bias is always there and always in the same direction, so whenever the
noise goes the same way the two add in full: -0.6 - 0.3 = -0.9.

Quadrature is the right way to add two random, independent pieces, which is why the worst case uses
it for noise and Phi together. Both scatter in either direction, so they rarely push hard the same
way at once. It is the wrong way to add a fixed shift to a scatter.

**Both together:**

| measure | how it combines | value |
|---|---|---|
| RMS | averages the starts, adds in quadrature | 0.48% |
| worst case | takes the worst start, adds linearly | 0.6 + 2 x 0.15 = 0.90% |

That is the factor of about 2 between the RMS and the worst case across the grid. The RMS describes a
typical run from a typical start. The worst case describes how far one run can be off when the start
isn't known, which is the question a tolerance asks. Phi widens the gap further: it adds to the
worst case's scatter, and the RMS leaves it out.

Even with a tolerance, the RMS chooses badly, because it under-reports the worst start:

| rule | choice | RMS | worst case |
|---|---|---|---|
| RMS within 1% | 0.5 s + 0.5 s | 0.86% | 1.52% |
| RMS within 0.5% | 10 s + 5 s | 0.50% | 1.14% |
| worst case within 1% | 7.5 s + 15 s | 0.49% | 0.99% |

At 0.5 s + 0.5 s the starts' mean errors are -0.98% (cold), -0.34% (hot0) and -1.06% (hot60). The
RMS averages hot0 in with the other two.

## 7. Why least MSE x time picks badly

### What the product assumes

MSE x time compares settings by asking: "if I spent the same total time on each, repeating runs and
averaging them, which ends up most accurate?" The single-run reading, "doubling the window should
halve the MSE, so if it falls faster, measure longer", rests on the same assumption. Halving per
doubling is the break-even point because it is what spending the extra time on a second,
independent run would give.

That holds only for the noise. Every run from a cold start has the same bias plus its own noise:

| run | bias | noise | error |
|---|---|---|---|
| 1 | -0.38 | +0.10 | -0.28 |
| 2 | -0.38 | -0.15 | -0.53 |
| 3 | -0.38 | +0.05 | -0.33 |
| 4 | -0.38 | -0.02 | -0.40 |
| **average** | **-0.38** | **-0.005** | **-0.385** |

The noise column averages to almost zero, because its values cancel. The bias column averages to
-0.38, because there's nothing to cancel. So averaging k runs divides only the noise part:

    MSE of the average of k runs = bias² + noise² / k        not        (bias² + noise²) / k

With the 25 s + 5 s numbers (bias part 0.092, noise part 0.010):

| runs averaged | total time | what MSE x time assumes | what you get |
|---|---|---|---|
| 1 | 30 s | 0.102, RMS 0.32% | 0.102, RMS 0.32% |
| 2 | 60 s | 0.051, RMS 0.23% | 0.097, RMS 0.31% |
| 10 | 300 s | 0.010, RMS 0.10% | 0.093, RMS 0.30% |
| any number | | towards 0 | never below 0.092, RMS 0.30% |

Ten times the cost takes the RMS from 0.32% to only 0.30%, because 90% of the MSE is bias, the part
repeats can't touch.

### Within one run: the fall is slow because it is the warm-up

Noise can never fall faster than halving per doubling of the window. That is the best case;
correlated noise, like the 33 s cycle, falls slower. So when MSE falls faster than half, it is the
bias shrinking. When it falls slower than half, it is either a large bias shrinking slowly or a
noise floor, and the rule can't tell these apart.

Discard 0.5 s, then measure longer and longer:

| measure T | MSE | change | MSE x T | RMS | worst case |
|---|---|---|---|---|---|
| 0.5 s | 0.745 | | **0.37** (least) | 0.86% | 1.52% |
| 1 s | 0.633 | x0.85 for x2 time | 0.63 | 0.80% | 1.40% |
| 2 s | 0.605 | x0.96 for x2 time | 1.21 | 0.78% | 1.41% |
| 5 s | 0.508 | x0.84 for x2.5 time | 2.54 | 0.71% | 1.33% |
| 10 s | 0.410 | x0.81 for x2 time | 4.10 | 0.64% | 1.22% |
| 20 s | 0.308 | x0.75 for x2 time | 6.17 | 0.56% | 1.08% |
| 33 s | 0.219 | x0.71 for x1.65 time | 7.24 | 0.47% | 0.95% |
| 66 s | 0.108 | x0.49 for x2 time | 7.14 | 0.33% | 0.78% |

MSE falls by only 5 to 25% per doubling, because the chip heats with a time constant of about 40 s,
so MSE x T rises from the first step and the rule stops at 0.5 s, 0.86% off on average and up to
1.5%. Measuring longer does help, from 1.52% to 0.95% at 33 s, just slowly.

| situation | MSE per doubling | rule says | right action |
|---|---|---|---|
| pure noise | halves | indifferent | stop once under the tolerance |
| bias shrinking quickly | falls faster than half | keep going | keep going |
| large bias, shrinking slowly (warm-up) | falls slower than half | stop | keep going, or discard more |
| noise floor (Phi, the 33 s cycle) | falls slower than half | stop | stop; more runs would help |

### On every row, and then choosing between rows

Applied to each discard in turn, the rule stops at 0.5 s every time:

| discard D | rule stops at | MSE | worst case |
|---|---|---|---|
| 0.5 s | 0.5 s | 0.745 | 1.52% |
| 5 s | 0.5 s | 0.471 | 1.36% |
| 10 s | 0.5 s | 0.334 | 1.30% |
| 20 s | 0.5 s | 0.210 | 1.09% |
| 30 s | 0.5 s | 0.121 | 1.05% |
| 60 s | 0.5 s | 0.025 | 0.68% |
| 120 s | 0.5 s | 0.050 | 0.80% |

That leaves the discard to be chosen, and the rule can't choose it:
- **Smallest MSE (or MSE x T)** picks 60 s + 0.5 s. MSE keeps falling with the discard, and the
  discard isn't counted as time, so a longer discard always looks better. It is accurate, but costs
  60.5 s, and the rule doesn't know that.
- **Smallest total time** picks 0.5 s + 0.5 s, which is 1.5% off.
- **Counting the discard, MSE x (D + T)**, picks 0 s + 0.5 s (worst case 1.21%). Its MSE is only
  about twice that of 25 s + 5 s at 1/60th of the time, so on precision per second, if repeated, it
  wins. But most of its error is warm-up bias, which repeats never remove.

## 8. The matrix

![gemm_pb: bias, 2 SD, worst case and MSE x T for every setting](mres/results/start_state/ss_focus_gemm_pb.png)

**How to read it.** Every square is one setting:
- **Rows** are the discard D, from 0 at the bottom to 120 s at the top.
- **Columns** are the measure time T, from 0.5 s to 66 s.
- The square at row 25, column 5 means "discard the first 25 s, then average the next 5 s", and
  costs 30 s.
- Green is a small error, red a large one. The top-right corner is empty: those windows would run
  into the late level each run is compared with.

**The four panels:**
1. **Bias**, the worst start's repeatable error (section 2). It is about 1.0 to 1.2% at the bottom,
   0.6 to 0.8% for discards of 5 to 20 s (the warm-up stalls there), and 0.4 to 0.5% by 30 to 40 s.
   Moving right helps a little too: a longer window averages later, more settled times. This panel
   is what makes power-bound kernels expensive.
2. **2 SD**, the random scatter, noise and Phi (sections 3 to 5). It is about 0.2 to 0.4%
   everywhere, smaller to the right. It never falls below about 0.17%, which is Phi.
3. **Worst case = panel 1 + panel 2**, the decision panel (section 5). The black contours mark 0.5,
   1 and 2%; everything above or right of the 1% line is within 1%. The square is the cheapest
   setting inside it, 7.5 s + 15 s. The line wiggles through the bias plateau, so 25 s + 5 s
   (0.87%) is the safer choice.
4. **MSE x T**, the original rule (section 7). Every row gets redder to the right, and every row's
   least value (the circles) is in the 0.5 s column.

**In short:** panel 3 answers the question you actually have: "what's the cheapest setting that's
good enough from any start?" Panel 4 answers "how should I split time between measuring longer and
repeating?" With bias present, that answer is always "measure as little as possible", which doesn't
help.

So the procedure uses the two ideas where each holds:
- the discard comes from the worst case against the tolerance, which deals with the bias;
- an efficiency product is used only for the parts that average away: if one run isn't enough, T
  for each repeat minimises (noise² + Phi²) x (D + T).
