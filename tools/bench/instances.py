"""Generate the instance sets of [DPS25, Sec. 5] with fplll's latticegen and record checksums.

The files are stored as latticegen writes them, with the q-vectors last, which is what the paper's
benchmarks gave every tool. BLASter reverses such a basis when it reads it.

    python3 tools/bench/instances.py --sets S1 S2          # generate, skip existing files
    python3 tools/bench/instances.py --sets S1 S2 --check  # recompute and compare checksums

Each set directory gets a SHA256SUMS file, so that two machines can be checked to hold the same
instances.

[DPS25] L. Ducas, L. N. Pulles, M. Stevens. Towards a Modern LLL Implementation. ASIACRYPT 2025.
https://eprint.iacr.org/2025/774
"""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (INSTANCES, OPT, SEEDS, SETS, bit_length, instance_path, latticegen_command, parse_range,
                    scramble, sha256)


def selected(set_name, dims=None, bits=None):
    """The (n, q) of a set, restricted to the dimensions `dims` and the bit lengths `bits` of q."""
    return [(n, q) for n, q in SETS[set_name]
            if (not dims or n in dims) and (not bits or bit_length(q) in bits)]


def generate(set_name, seeds, force, dims=None, bits=None):
    out_dir = INSTANCES / set_name
    out_dir.mkdir(parents=True, exist_ok=True)
    commands = []
    params = selected(set_name, dims, bits)
    for n, q in params:
        for seed in seeds:
            path = instance_path(set_name, n, q, seed)
            cmd = latticegen_command(n, q, seed)
            scrambled = isinstance(q, str) and q.startswith("scrambled")
            post = f" | scramble {bit_length(q)} {seed}" if scrambled else ""
            commands.append(" ".join(["latticegen"] + cmd[1:]) + post + f" > {path.name}")
            if path.exists() and not force:
                continue
            if scrambled:
                text = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
                path.write_text(scramble(text, bit_length(q), seed))
                continue
            with open(path, "w") as f:
                subprocess.run(cmd, stdout=f, check=True)
    sums = {p.name: sha256(p) for p in sorted(out_dir.glob("*.lat"))}
    (out_dir / "SHA256SUMS").write_text("".join(f"{h}  {name}\n" for name, h in sums.items()))
    version = subprocess.run([str(OPT / "bin" / "fplll"), "--version"], capture_output=True, text=True)
    meta = {
        "set": set_name,
        "parameters": params,
        "seeds": list(seeds),
        "generator": version.stdout.splitlines()[0] if version.stdout else "unknown",
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commands": commands,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"{set_name}: {len(sums)} instances in {out_dir}")


def check(set_name):
    out_dir = INSTANCES / set_name
    expected = {}
    for line in (out_dir / "SHA256SUMS").read_text().splitlines():
        h, name = line.split(None, 1)
        expected[name.strip()] = h
    bad = [name for name, h in expected.items() if sha256(out_dir / name) != h]
    print(f"{set_name}: {len(expected) - len(bad)}/{len(expected)} checksums match")
    return not bad


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sets", nargs="+", default=["S1", "S2"], choices=sorted(SETS))
    ap.add_argument("--seeds", default=f"{SEEDS[0]}-{SEEDS[-1]}")
    ap.add_argument("--force", action="store_true", help="regenerate existing files")
    ap.add_argument("--check", action="store_true", help="only compare checksums")
    ap.add_argument("--dims", help="only these dimensions, such as 128,256 or 16-64")
    ap.add_argument("--bits", help="only moduli of these bit lengths, such as 30-40 (S3, S3X)")
    args = ap.parse_args()
    if args.check:
        sys.exit(0 if all([check(s) for s in args.sets]) else 1)
    dims = set(parse_range(args.dims)) if args.dims else None
    bits = set(parse_range(args.bits)) if args.bits else None
    for s in args.sets:
        generate(s, parse_range(args.seeds), args.force, dims, bits)


if __name__ == "__main__":
    main()
