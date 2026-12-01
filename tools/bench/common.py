"""Shared helpers of the benchmark tools: paths, instance sets, machine and version information.

The instance sets are those of [DPS25, Sec. 5]: q-ary lattices from fplll's `latticegen`.

[DPS25] L. Ducas, L. N. Pulles, M. Stevens. Towards a Modern LLL Implementation. ASIACRYPT 2025.
https://eprint.iacr.org/2025/774
"""

import hashlib
import os
import platform
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "bench"
OPT = BENCH / "opt"
INSTANCES = BENCH / "instances"
RESULTS = BENCH / "results"
OUTPUTS = BENCH / "out"


def is_prime(n):
    """Miller-Rabin with the first twelve primes as bases, which decides exactly every
    n < 3.3 * 10^24, beyond the 64-bit moduli used here."""
    if n < 2:
        return False
    bases = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    for p in bases:
        if n % p == 0:
            return n == p
    if n >= 3_317_044_064_679_887_385_961_981:
        raise ValueError("is_prime is exact only below 3.3e24")
    d, r = n - 1, 0
    while d % 2 == 0:
        d, r = d // 2, r + 1
    for a in bases:
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def next_prime(n):
    """The smallest prime >= n, as BLASter's benchmark_small_dim.py computes it."""
    while not is_prime(n):
        n += 1
    return n


def prev_prime(n):
    """The largest prime <= n."""
    while not is_prime(n):
        n -= 1
    return n


# S1: [DPS25, Sec. 5.2], q the smallest prime above 2^(n/8). S2: [DPS25, Sec. 5.3].
SETS = {
    "S1": [(n, next_prime(2 ** (n // 8))) for n in range(48, 241, 16)],
    "S2": [(128, 631), (256, 829561), (512, 968665207), (1024, 968665207)],
    # S2 extended to n = 2048 with the same modulus (not in [DPS25]).
    "S2X": [(2048, 968665207)],
    # n = 2048 with a 32.09-bit prime, large enough for flatter to reduce these bases (not in
    # [DPS25]).
    "S2Y": [(2048, 4563402761)],
    # The admissible region of [DPS25, Sec. 5.4, Fig. 8]: n = 16, 32, ..., 512 and lg q = 10 to 64,
    # with q the largest prime of that many bits where [DPS25] draws a random one. S3X continues
    # it to n = 1024 and 2048 (not in [DPS25]). Generated on demand (--dims, --bits).
    "S3": [(n, prev_prime(2 ** b)) for n in range(16, 513, 16) for b in range(10, 65)],
    "S3X": [(n, prev_prime(2 ** b)) for n in (1024, 2048) for b in range(10, 65)],
    # Other families, from fplll's latticegen (not in [DPS25]): knapsack-like bases n x (n + 1)
    # (`r n b`), uniform ones (`u n b`), NTRU-like ones of order n with a random modulus of b
    # bits (`n n/2 b b`), with entries of up to 512 bits, and uniform bases with 16-bit entries
    # scrambled by a random unimodular matrix until their entries have b bits (`scramble`). In
    # place of q, a family key such as "knapsack62", see `family_args`.
    "S4": [(n, f"{f}{b}") for f, dims, bits in (("knapsack", (64, 128, 256), (32, 62, 128, 512)),
                                                ("uniform", (64, 128, 256), (32, 62, 100)),
                                                ("ntru", (128, 256, 512), (32, 62, 128)),
                                                ("scrambled", (64, 128, 256), (64, 128)))
           for n in dims for b in bits],
}
SEEDS = list(range(10))


def instance_path(set_name, n, q, seed):
    if isinstance(q, str):
        return INSTANCES / set_name / f"n{n}_{q}_s{seed}.lat"
    return INSTANCES / set_name / f"n{n}_q{q}_s{seed}.lat"


def family_args(n, key):
    """The latticegen arguments of a family key of S4, such as "knapsack62". A scrambled basis
    starts from a uniform one with 16-bit entries, see `scramble`."""
    m = re.fullmatch(r"([a-z]+)(\d+)", key)
    family, bits = m[1], m[2]
    return {"knapsack": ["r", str(n), bits], "uniform": ["u", str(n), bits],
            "ntru": ["n", str(n // 2), bits, "b"], "scrambled": ["u", str(n), "16"]}[family]


def scramble(text, bits, seed):
    """The basis in fplll's format `text` times a random unimodular matrix: row additions
    b_i += c b_j with i != j and c in [-256, 256], drawn from splitmix64 seeded with `seed`, until
    an entry has `bits` bits."""
    rows = [[int(x) for x in line.split()] for line in re.findall(r"\[([^\[\]]+)\]", text)]
    state = seed

    def draw(k):
        nonlocal state
        state = (state + 0x9E3779B97F4A7C15) & (2**64 - 1)
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & (2**64 - 1)
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & (2**64 - 1)
        return (z ^ (z >> 31)) % k

    n = len(rows)
    while max(abs(x) for r in rows for x in r).bit_length() < bits:
        i, j = draw(n), draw(n)
        c = draw(513) - 256
        if i != j and c != 0:
            rows[i] = [a + c * b for a, b in zip(rows[i], rows[j])]
    return "[" + "\n".join("[" + " ".join(map(str, r)) + "]" for r in rows) + "\n]\n"


def bit_length(q):
    """The bit length of a modulus, or the entry size of a family key."""
    return q.bit_length() if isinstance(q, int) else int(re.search(r"\d+$", q)[0])


def latticegen_command(n, q, seed):
    """latticegen -randseed s q n n/2 q q, as in [DPS25, Sec. 5.1], or the family of a key."""
    cmd = [str(OPT / "bin" / "latticegen"), "-randseed", str(seed)]
    if isinstance(q, str):
        return cmd + family_args(n, q)
    return cmd + ["q", str(n), str(n // 2), str(q), "q"]


def parse_range(text):
    """'0-3,7' -> [0, 1, 2, 3, 7]."""
    out = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def machine():
    """CPU model, logical CPUs, memory and OS of this machine."""
    info = {"os": f"{platform.system()} {platform.release()}", "cpus": os.cpu_count()}
    if platform.system() == "Darwin":
        info["cpu"] = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
        mem = _run(["sysctl", "-n", "hw.memsize"])
        info["mem_gb"] = round(int(mem) / 2**30) if mem else None
    else:
        model = ""
        try:
            with open("/proc/cpuinfo") as f:
                m = re.search(r"model name\s*:\s*(.+)", f.read())
                model = m.group(1).strip() if m else ""
            with open("/proc/meminfo") as f:
                m = re.search(r"MemTotal:\s*(\d+) kB", f.read())
                info["mem_gb"] = round(int(m.group(1)) / 2**20) if m else None
        except OSError:
            pass
        info["cpu"] = model
    return info


def machine_tag():
    """A short name for result files: $LATRED_MACHINE, or the host name without its domain."""
    return os.environ.get("LATRED_MACHINE") or platform.node().split(".")[0] or "unknown"


def git_commit():
    """The latred commit, with -dirty for uncommitted changes. A copy that is not a git checkout
    gives the content of its REVISION file, written when the copy was made."""
    commit = _run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"])
    if not commit:
        rev = ROOT / "REVISION"
        return rev.read_text().strip() if rev.exists() else ""
    dirty = _run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"])
    return commit + ("-dirty" if dirty else "")


def versions():
    """The tool versions that tools/setup/competitors.sh recorded."""
    out = {}
    path = OPT / "VERSIONS.txt"
    if path.exists():
        for line in path.read_text().splitlines():
            if ": " in line:
                k, v = line.split(": ", 1)
                out[k] = v
    return out
