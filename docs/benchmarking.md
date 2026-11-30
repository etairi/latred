# Benchmarking

The scripts in `tools/` run lattice reduction tools on the instance sets of [DPS25, Sec. 5],
check every output with `latred verify`, and record time, memory and the quality of the output
as CSV. The tools are latred, fplll [fplll], flatter [RH23] and BLASter [DPS25]. The scripts run on Linux
and macOS, and everything they build or write goes into the `bench/` directory, which git
ignores. [performance.md](performance.md) gives the results of these scripts for latred 0.2.0.

## Setup

1. `cargo build --release`. The harness verifies outputs with `target/release/latred`.
2. `tools/setup/competitors.sh` builds the tools at pinned versions: fplll 5.5.0 (the `fplll`
   and `latticegen` commands), flatter at commit `d2b8026` and BLASter at commit `a3ce954` with
   Eigen 5.0.0, in a Python virtual environment. The header of the script lists the packages it
   needs on Ubuntu and on macOS with Homebrew. `bench/opt/VERSIONS.txt` records what was built.
   `JOBS` sets the number of parallel build jobs.
3. `python3 tools/bench/instances.py` generates the instance sets with `latticegen` and writes
   their SHA-256 sums. `--check` compares existing files with the sums, so that two machines can
   confirm that they run the same instances.

## Instance sets

All sets hold q-ary bases from `latticegen -randseed s q n n/2 q q`, for the seeds
$`s = 0, \dots, 9`$, kept as `latticegen` writes them, with the $`n/2`$ vectors $`q\,\mathbf{e}_j`$
last.

| set | dimensions $`n`$ | modulus $`q`$ |
|---|---|---|
| S1 [DPS25, Sec. 5.2] | 48, 64, …, 240 | the smallest prime above $`2^{n/8}`$ |
| S2 [DPS25, Sec. 5.3] | 128, 256, 512, 1024 | 631, 829561, 968665207, 968665207 |
| S2X, S2 extended | 2048 | 968665207 |
| S2Y | 2048 | 4563402761, a prime above $`2^{32}`$ |

flatter returns the bases of S2X unchanged, as described in
[performance.md](performance.md#notes). S2Y has a modulus large enough for flatter to reduce its
bases.

## Runs

```sh
python3 tools/bench/run.py --set S1 --tool fplll --jobs 8 --cpus 0-15
python3 tools/bench/run.py --set S2 --tool flatter --threads 16 --cpus 0-15 --dims 128,256
python3 tools/bench/run.py --set S2 --tool blaster --threads 16 --blas-threads 1 --cpus 0-15
python3 tools/bench/run.py --set S2 --tool latred --threads 16 --depth 4 --cpus 0-15
```

The tools run with their defaults:

- fplll: `fplll FILE`, which is LLL with $`\delta = 0.99`$ and $`\eta = 0.51`$, on one thread.
- flatter: `flatter FILE OUT` with `OMP_NUM_THREADS` set to `--threads`, and `-alpha 0.043` from
  $`n = 1024`$ on, as in [DPS25, Fig. 6] at $`n = 1024`$. `--flatter-alpha A` passes `-alpha A`
  at every dimension instead.
- BLASter: `python src/app.py -i FILE -o OUT -j THREADS -v`, which uses Seysen's reduction and
  segments of 64 vectors. Its BLAS library has its own threads, which `--blas-threads` sets
  through `OPENBLAS_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS` and `MKL_NUM_THREADS`. It defaults to
  `--threads`. The runs of [DPS25] used one BLAS thread.
- latred: `latred lll FILE -o OUT -j THREADS -v`, which uses Seysen's reduction, segments of 64
  to 128 vectors chosen from the dimension and a final size reduction, see
  [reduction.md](reduction.md).

`--depth D` runs BLASter or latred with deep insertions of depth $`D`$. `--extra` passes more
options to them, for example `--extra="--global size"` for latred, and `--tag` names such a
variant in the configuration, and so in the name of the CSV file.

`--jobs` runs several instances at once. On Linux, `--cpus` pins each job to its own share of
the listed CPUs with `taskset`, and `--shared-cpus` gives every job all of them instead, for a
machine that other work keeps busy. `--dims` and `--seeds` select part of a set, `--timeout`
limits each instance (4 hours by default), and `--resume` skips the instances already in the CSV
file. Wall time is measured around the process. User time, system time and peak memory come from
`wait4`. For BLASter and latred, the CSV file also records the iteration count and the time
breakdown that they print with `-v`. Each row records the latred commit. In a copy of the
repository that is not a git checkout, a `REVISION` file at its root gives the commit instead.

Each instance ends with one of these statuses:

| status | meaning |
|---|---|
| `ok` | the output is verified to generate the lattice of the input |
| `unverified` | the lattice check failed or was not possible |
| `bad-output` | `latred verify` could not process the output: malformed, of the wrong shape, or with linearly dependent rows |
| `error` | the tool failed or wrote no output |
| `timeout` | the tool was stopped at the time limit |

The LLL conditions of every verified output are recorded as well, with $`\delta = 0.99`$ and
$`\eta = 0.51`$, as described in [verification.md](verification.md).

`python3 tools/bench/summarize.py bench/results/*.csv` prints a Markdown table with one row per
machine, set, dimension, tool, variant (such as `--depth 4`) and thread counts. It gives the number of verified outputs, the
mean and standard deviation of their wall time and slope, their mean root Hermite factor, and
how many of them are LLL-reduced and weakly reduced.

## Issues found while building the tools

- flatter asks CMake for Eigen 3.3, and Eigen 5 does not declare itself compatible. Ubuntu
  ships Eigen 3.4, which flatter accepts. On macOS, where Homebrew has Eigen 5, the script
  downloads Eigen 3.4.0 for flatter.
- On macOS with Apple clang 21, flatter's build stops on `-Woverloaded-virtual` warnings from
  fplll's `gso.h`, because flatter compiles with `-Werror`. After such a failure, the script
  builds flatter again without `-Werror`, and `VERSIONS.txt` records it.
- BLASter's `setup.py` passes `-fopenmp`, which Apple clang rejects. On macOS the script patches
  it to `-Xpreprocessor -fopenmp` with Homebrew's `libomp`.

## References

[DPS25] L. Ducas, L. N. Pulles, M. Stevens. Towards a Modern LLL Implementation. ASIACRYPT 2025.
https://eprint.iacr.org/2025/774. Code: BLASter, https://github.com/ludopulles/BLASter

[fplll] The FPLLL development team. fplll, a lattice reduction library, version 5.5.0, 2024.
https://github.com/fplll/fplll

[RH23] K. Ryan, N. Heninger. Fast Practical Lattice Reduction through Iterated Compression. CRYPTO
2023. https://eprint.iacr.org/2023/237. Code: flatter, https://github.com/keeganryan/flatter
