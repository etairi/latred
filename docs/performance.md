# Performance

How long latred 0.2.0, BLASter [DPS25], flatter [RH23] and fplll [fplll] take to reduce the q-ary
bases of [DPS25], measured with the harness of [benchmarking.md](benchmarking.md). Every output of
latred, BLASter and fplll in these tables generates the same lattice as its input. Every output of
latred and fplll is also δ-LLL-reduced, for δ = 0.99 and η = 0.51. BLASter returns bases that
satisfy Lovász' condition without being size-reduced, as described in
[reduction.md](reduction.md#differences-from-blaster). flatter reduces towards a different goal,
described below. Every output of latred in these tables was also checked with other libraries, as
described in [verification.md](verification.md#checking-with-other-libraries): FLINT certified
that it is δ-LLL-reduced and proved that it generates the lattice of its input, and fplll's proved
LLL returned it unchanged.

## Setup

- **Machine.** A virtual machine with 128 cores of an AMD EPYC (Milan) processor, shared with
  other users' jobs: the load average was between 81 and 85 when the runs started. Each run was
  pinned to one NUMA node of 16 cores.
- **Instances.** The sets S1 and S2 of [DPS25, Sec. 5.2 and 5.3]: q-ary bases of dimension n with
  n/2 q-vectors, 10 per dimension. S1 takes for q the smallest prime above 2<sup>n/8</sup>, and S2
  the moduli of [DPS25]. S2X extends S2 to n = 2048 with the modulus 968665207 that S2 uses at
  n = 512 and 1024. S2Y has 3 bases of dimension 2048 with the modulus 4563402761, a prime above
  2<sup>32</sup>, for which flatter does reduce the bases.
- **Tools.** latred 0.2.0 with its default parameters. Later versions return the same bases on
  S2, but since 0.2.1 the final check computes a double-double R-factor at dimensions 512 and
  1024. In medians of 10 alternating runs with 8 threads, 0.2.0 took 1.90 s and 4.11 s there,
  0.2.1 2.06 s and 4.80 s, and 0.2.2, whose double-double decomposition is faster, 2.01 s and
  4.26 s; at dimension 256 all three took 0.43 s. BLASter at commit a3ce954 with the given
  number of threads and one BLAS thread (NumPy's OpenBLAS 0.3.34). flatter at commit d2b8026,
  with `-alpha 0.043` from n = 1024 on, as in [DPS25, Fig. 6]. fplll 5.5.0 with its defaults, on
  one thread.
- **Times** are means over the 10 bases of a dimension, for the whole run of the program,
  including reading and writing the bases. The factor after a time is that time divided by
  latred's, both before rounding. BLASter takes between 0.53 and 0.61 s at every dimension up to
  96, which suggests that most of that is the start of its Python program.

## LLL at 8 threads

fplll runs on one thread.

| set | n | latred | BLASter | flatter | fplll |
|---|---|---|---|---|---|
| S1 | 48 | 0.009 s | 0.534 s (60.0×) | 0.182 s (20.4×) | 0.030 s (3.4×) |
| S1 | 64 | 0.014 s | 0.553 s (39.2×) | 0.341 s (24.2×) | 0.108 s (7.7×) |
| S1 | 80 | 0.024 s | 0.575 s (24.2×) | 0.635 s (26.8×) | 0.274 s (11.5×) |
| S1 | 96 | 0.038 s | 0.611 s (16.2×) | 1.44 s (38.2×) | 0.430 s (11.4×) |
| S1 | 112 | 0.055 s | 0.652 s (11.9×) | 2.21 s (40.3×) | 1.02 s (18.7×) |
| S1 | 128 | 0.078 s | 0.710 s (9.1×) | 3.30 s (42.0×) | 1.63 s (20.8×) |
| S1 | 144 | 0.195 s | 0.795 s (4.1×) | 4.93 s (25.2×) | 2.69 s (13.8×) |
| S1 | 160 | 0.234 s | 0.895 s (3.8×) | 7.35 s (31.4×) | 4.46 s (19.0×) |
| S1 | 176 | 0.285 s | 1.01 s (3.5×) | 10.6 s (37.2×) | 7.21 s (25.3×) |
| S1 | 192 | 0.330 s | 1.19 s (3.6×) | 21.5 s (65.3×) | 65.9 s (200×) |
| S1 | 208 | 0.400 s | 1.33 s (3.3×) | 19.7 s (49.3×) | 192 s (481×) |
| S1 | 224 | 0.482 s | 1.53 s (3.2×) | 26.0 s (53.9×) | 462 s (958×) |
| S1 | 240 | 0.568 s | 1.72 s (3.0×) | 33.0 s (58.0×) | 984 s (1732×) |
| S2 | 128 | 0.053 s | 0.635 s (11.9×) | 1.76 s (33.1×) | 0.810 s (15.2×) |
| S2 | 256 | 0.466 s | 1.46 s (3.1×) | 23.9 s (51.2×) | 420 s (900×) |
| S2 | 512 | 2.12 s | 11.5 s (5.4×) | 168 s (79.4×) | 4.7 h (7896×) |
| S2 | 1024 | 4.10 s | 62.1 s (15.1×) | 968 s (236×) | 30.4 h (26701×) |
| S2X | 2048 | 8.67 s | 348 s (40.1×) | not comparable | not measured yet |
| S2Y | 2048 | 13.4 s | 420 s (31.3×) | 3546 s (264×)[^s2y] | not measured |

[^s2y]: Means over the 3 bases of S2Y, with flatter's `-alpha 0.0313`, just above 0.031281, to
    which flatter raises smaller values. flatter returned size-reduced bases that do not satisfy
    Lovász' condition: its time is to its own goal, not to a δ-LLL-reduced basis.

## LLL on one thread

| set | n | latred | BLASter | fplll |
|---|---|---|---|---|
| S1 | 48 | 0.010 s | 0.554 s (57.1×) | 0.030 s (3.1×) |
| S1 | 64 | 0.015 s | 0.574 s (37.3×) | 0.108 s (7.0×) |
| S1 | 80 | 0.024 s | 0.595 s (25.1×) | 0.274 s (11.6×) |
| S1 | 96 | 0.038 s | 0.632 s (16.7×) | 0.430 s (11.4×) |
| S1 | 112 | 0.056 s | 0.687 s (12.2×) | 1.02 s (18.2×) |
| S1 | 128 | 0.090 s | 0.771 s (8.6×) | 1.63 s (18.1×) |
| S1 | 144 | 0.217 s | 0.868 s (4.0×) | 2.69 s (12.4×) |
| S1 | 160 | 0.268 s | 1.03 s (3.9×) | 4.46 s (16.6×) |
| S1 | 176 | 0.338 s | 1.22 s (3.6×) | 7.21 s (21.3×) |
| S1 | 192 | 0.432 s | 1.49 s (3.5×) | 65.9 s (152×) |
| S1 | 208 | 0.539 s | 1.77 s (3.3×) | 192 s (357×) |
| S1 | 224 | 0.673 s | 2.08 s (3.1×) | 462 s (687×) |
| S1 | 240 | 0.850 s | 2.55 s (3.0×) | 984 s (1158×) |
| S2 | 128 | 0.070 s | 0.647 s (9.2×) | 0.810 s (11.6×) |
| S2 | 256 | 0.675 s | 2.11 s (3.1×) | 420 s (622×) |
| S2 | 512 | 4.59 s | 19.0 s (4.1×) | 4.7 h (3648×) |
| S2 | 1024 | 11.5 s | 133 s (11.6×) | 30.4 h (9513×) |
| S2X | 2048 | 23.5 s | not measured | not measured yet |

## Deep-LLL at 8 threads

latred with `--depth 4` and BLASter with deep insertions of depth 4.

| set | n | latred | BLASter |
|---|---|---|---|
| S1 | 48 | 0.010 s | 0.576 s (56.5×) |
| S1 | 64 | 0.018 s | 0.603 s (33.3×) |
| S1 | 80 | 0.038 s | 0.648 s (16.9×) |
| S1 | 96 | 0.068 s | 0.727 s (10.7×) |
| S1 | 112 | 0.100 s | 0.813 s (8.1×) |
| S1 | 128 | 0.140 s | 0.909 s (6.5×) |
| S1 | 144 | 0.284 s | 1.05 s (3.7×) |
| S1 | 160 | 0.362 s | 1.23 s (3.4×) |
| S1 | 176 | 0.482 s | 1.51 s (3.1×) |
| S1 | 192 | 0.540 s | 1.79 s (3.3×) |
| S1 | 208 | 0.652 s | 2.02 s (3.1×) |
| S1 | 224 | 0.857 s | 2.41 s (2.8×) |
| S1 | 240 | 1.01 s | 2.90 s (2.9×) |
| S2 | 128 | 0.100 s | 0.782 s (7.8×) |
| S2 | 256 | 1.03 s | 3.13 s (3.0×) |
| S2 | 512 | 9.59 s | 39.8 s (4.2×) |
| S2 | 1024 | 42.9 s | 433 s (10.1×) |
| S2X | 2048 | 113 s | not measured |

## Number of threads

latred's LLL with 1 to 8 threads:

| set | n | 1 | 2 | 4 | 8 |
|---|---|---|---|---|---|
| S2 | 512 | 4.59 s | 2.98 s | 2.27 s | 2.12 s |
| S2 | 1024 | 11.5 s | 7.18 s | 4.80 s | 4.10 s |
| S2X | 2048 | 23.5 s | 13.9 s | 9.62 s | 8.67 s |

BLASter and flatter were also run with 1, 2 and 4 threads. BLASter was fastest with 4 or 8
threads, depending on the dimension. flatter was fastest with 2 threads below n = 80, with 4
threads at n = 128 in S2, and with 8 threads otherwise. At every dimension, latred's fastest time
was below the fastest time of every other tool. The smallest margins were 3.0 times, against
BLASter with 4 threads at n = 240 in S1 (1.67 s against 0.564 s for latred with 4 threads), and
3.3 times, against fplll at n = 48 in S1 (0.030 s against 0.009 s).

## Notes

- **flatter at n = 2048.** flatter does not aim at the LLL conditions. It reduces a basis until
  its profile meets a goal set by `-alpha`, a bound on the decrease of lg ‖**b**<sub>i</sub><sup>\*</sup>‖
  across the whole basis and across its halves. The input bases of S2X meet that goal for every
  value of `-alpha` that flatter accepts, since it raises smaller values to 0.031281, and flatter
  returns them unchanged after about 80 s. By flatter's source code, at this dimension such bases
  fail the goal only for moduli above about 2<sup>32</sup>. With the modulus of S2Y, flatter
  reduced them in 59 minutes on average.
- **fplll at n = 2048** has not finished yet. It took 30.4 hours per basis at n = 1024.
- **Quality.** latred and BLASter return bases with nearly the same profiles: at n = 1024 in S2,
  the mean slope of lg ‖**b**<sub>i</sub><sup>\*</sup>‖ is −0.04070 for latred and −0.04068 for
  BLASter, against −0.04632 for fplll and −0.03799 for flatter.

## References

[DPS25] L. Ducas, L. N. Pulles, M. Stevens. Towards a Modern LLL Implementation. ASIACRYPT 2025.
https://eprint.iacr.org/2025/774. Code: BLASter, https://github.com/ludopulles/BLASter

[fplll] The FPLLL development team. fplll, a lattice reduction library, version 5.5.0, 2024.
https://github.com/fplll/fplll

[RH23] K. Ryan, N. Heninger. Fast Practical Lattice Reduction through Iterated Compression. CRYPTO
2023. https://eprint.iacr.org/2023/237. Code: flatter, https://github.com/keeganryan/flatter
