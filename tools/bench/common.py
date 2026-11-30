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
    if n < 2:
        return False
    i = 2
    while i * i <= n:
        if n % i == 0:
            return False
        i += 1
    return True


def next_prime(n):
    """The smallest prime >= n, as BLASter's benchmark_small_dim.py computes it."""
    while not is_prime(n):
        n += 1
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
}
SEEDS = list(range(10))


def instance_path(set_name, n, q, seed):
    return INSTANCES / set_name / f"n{n}_q{q}_s{seed}.lat"


def latticegen_command(n, q, seed):
    """latticegen -randseed s q n n/2 q q, as in [DPS25, Sec. 5.1]."""
    return [str(OPT / "bin" / "latticegen"), "-randseed", str(seed), "q", str(n), str(n // 2), str(q), "q"]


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
