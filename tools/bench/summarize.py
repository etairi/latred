"""Summarize benchmark CSV files as Markdown tables, one row per machine, set, dimension, tool,
variant and thread counts.

    python3 tools/bench/summarize.py bench/results/*.csv

Times are means over the instances that finished and passed the lattice check, with the
standard deviation. "ok" counts those instances out of all that were run. The variant of a
BLASter or latred run is the options after `-v` in its command, such as `--depth 4`.
"""

import argparse
import csv
import statistics
from collections import defaultdict


def mean_sd(values):
    if not values:
        return "", ""
    m = statistics.fmean(values)
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return m, sd


def fmt(x, digits):
    return "" if x == "" else f"{x:.{digits}f}"


def variant(row):
    """The options of a BLASter or latred run beyond the standard ones, from its command."""
    words = row.get("command", "").split()
    if row["tool"] in ("blaster", "latred") and "-v" in words:
        return " ".join(words[words.index("-v") + 1:])
    return ""


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+")
    args = ap.parse_args()
    groups = defaultdict(list)
    for path in args.files:
        with open(path) as f:
            for r in csv.DictReader(f):
                key = (r["machine"], r["set"], int(r["n"]), r["tool"], variant(r), r["threads"],
                       r["blas_threads"], r["q"])
                groups[key].append(r)
    print("| machine | set | n | q | tool | variant | threads | BLAS threads | ok | wall (s) | sd | slope | sd | rhf | LLL-reduced | weakly reduced |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for key in sorted(groups, key=lambda k: (k[0], k[1], k[2], k[7], k[3], k[4], int(k[5] or 0), k[6])):
        rows = groups[key]
        ok = [r for r in rows if r["status"] == "ok"]
        wall_m, wall_sd = mean_sd([float(r["wall_s"]) for r in ok])
        sl_m, sl_sd = mean_sd([float(r["slope"]) for r in ok])
        rhf_m, _ = mean_sd([float(r["rhf"]) for r in ok])
        lll = sum(r["lll_reduced"] == "True" for r in ok)
        weak = sum(r["weakly_reduced"] == "True" for r in ok)
        m, s, n, tool, var, threads, blas, q = key
        print(f"| {m} | {s} | {n} | {q} | {tool} | {var or '-'} | {threads} | {blas or '-'} | {len(ok)}/{len(rows)} | "
              f"{fmt(wall_m, 3)} | {fmt(wall_sd, 3)} | {fmt(sl_m, 5)} | {fmt(sl_sd, 5)} | "
              f"{fmt(rhf_m, 5)} | {lll}/{len(ok)} | {weak}/{len(ok)} |")


if __name__ == "__main__":
    main()
