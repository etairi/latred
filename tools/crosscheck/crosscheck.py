"""Checks latred's reductions with other libraries: FLINT, fplll and, optionally, NTL.

    python3 tools/crosscheck/crosscheck.py families [--dims 20,40,80] [--seeds 0-1] [--jobs 4]
    python3 tools/crosscheck/crosscheck.py outputs --set S2 --dir latred-t8 [--dims 512,1024]
    python3 tools/crosscheck/crosscheck.py reference [--dims 10,20,30,40,50,60] [--seeds 0-2]

`families` generates bases of fplll's latticegen families, reduces them with latred and checks
every output twice: with xcheck (FLINT: a certificate of the LLL conditions and an exact proof
that the output generates the input's lattice), and with fplll's proved LLL, which must return
the output unchanged. `outputs` runs the same checks on the outputs that tools/bench/run.py left
in bench/out. `reference` runs latred's exact reference LLL (Cohen's integral LLL with
delta = 99/100) and NTL's exact LLL, which implements the same algorithm, through SageMath, and
compares their bases entry by entry.

xcheck comes from tools/crosscheck/build.sh, fplll and latticegen from bench/opt/bin or the PATH,
latred from target/release (cargo build --release -p latred-cli). Generated bases and outputs go
into bench/crosscheck. One CSV row per case goes to --out. The exit status is 1 when a check
failed and 0 otherwise. An error that latred reports instead of returning a basis, such as an
integer overflow, is recorded but is not a failure.
"""
import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bench"))
from common import BENCH, OPT, OUTPUTS, ROOT, SETS, instance_path, parse_range  # noqa: E402

WORK = BENCH / "crosscheck"

# latticegen arguments for a basis of n rows, n even where the family needs it.
FAMILIES = {
    "uniform": lambda n: ["u", n, 30],
    "knapsack": lambda n: ["r", n, 40],
    "simdioph": lambda n: ["s", n - 1, 30, 15],
    "ntru": lambda n: ["n", n // 2, 20, "b"],
    "ntru-qfirst": lambda n: ["N", n // 2, 20, "b"],
    "qary": lambda n: ["q", n, n // 2, 20, "p"],
    "triangular": lambda n: ["t", n, 0.6],
}
REFERENCE_FAMILIES = ["uniform", "knapsack", "simdioph", "qary", "ntru"]


def rows(text):
    """The rows of a basis in fplll's text format, as tuples of integers."""
    return [tuple(int(x) for x in r.split()) for r in re.findall(r"\[([-\d\s]+)\]", text)]


def tool(name, explicit=None):
    """An explicit path, else bench/opt/bin, else the PATH."""
    if explicit:
        return str(explicit)
    local = OPT / "bin" / name
    if local.exists():
        return str(local)
    found = shutil.which(name)
    if not found:
        sys.exit(f"crosscheck: {name} not found (see the top of {Path(__file__).name})")
    return found


def run(cmd, timeout, **kw):
    try:
        return subprocess.run([str(c) for c in cmd], capture_output=True, text=True, timeout=timeout, **kw)
    except subprocess.TimeoutExpired:
        return None


def xcheck(args, inp, out, extra=()):
    """xcheck's report as a dict, with "xcheck_error" when it did not produce one."""
    p = run([args.xcheck, inp, out, *extra], args.timeout)
    if p is None:
        return {"xcheck_error": "timeout"}
    try:
        report = json.loads(p.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {"xcheck_error": (p.stderr.strip() or f"exit {p.returncode}")[-200:]}
    if p.returncode == 2:
        report["xcheck_error"] = p.stderr.strip()[-200:]
    return report


def fixpoint(args, path):
    """Whether fplll's proved LLL returns the basis in `path` unchanged, compared as integers."""
    p = run([args.fplll, "-a", "lll", "-m", "proved", path], args.timeout)
    if p is None:
        return "error: timeout"
    before, after = rows(Path(path).read_text()), rows(p.stdout)
    if p.returncode != 0 or len(after) != len(before):
        return f"error: fplll exit {p.returncode}, {len(after)} rows"
    changed = sum(a != b for a, b in zip(before, after))
    return "unchanged" if changed == 0 else f"changed {changed} rows"


def verdict(row):
    """'ok', 'latred error' or 'FAILED' for a row with xcheck's and fplll's results."""
    if row.get("latred") not in (None, "ok"):
        return "latred error"
    lll_ok = row.get("lll") in ("certified_d", "certified_mpfr128", "certified_mpfr512", "exact_true",
                                "not_checked")
    good = (lll_ok and row.get("lattice") == "same" and not row.get("xcheck_error")
            and row.get("fixpoint") in ("unchanged", "not run"))
    return "ok" if good else "FAILED"


def check_output(args, inp, out, lll=True):
    extra = [] if lll else ["--no-lll"]
    if lll and len(rows(Path(inp).read_text())) <= 160:
        extra.append("--exact")
    report = xcheck(args, inp, out, extra)
    row = {k: report.get(k) for k in ("lll", "lattice", "lattice_by", "xcheck_error")}
    row["fixpoint"] = fixpoint(args, out) if lll and not args.no_fixpoint else "not run"
    return row


def families(args):
    cases = [(f, n, s) for f in args.families for n in args.dims for s in args.seeds
             if not (f.startswith("ntru") and n % 2)]
    work = WORK / "families"
    work.mkdir(parents=True, exist_ok=True)

    def one(case):
        fam, n, seed = case
        name = f"{fam}-n{n}-s{seed}"
        inp, out = work / f"{name}.lat", work / f"{name}-out.lat"
        row = {"family": fam, "n": n, "seed": seed}
        g = run([args.latticegen, "-randseed", seed, *FAMILIES[fam](n)], args.timeout)
        if g is None or g.returncode != 0 or not rows(g.stdout):
            return dict(row, verdict="FAILED", error="latticegen failed")
        inp.write_text(g.stdout)
        t = time.perf_counter()
        p = run([args.latred, "lll", inp, "-o", out, *args.latred_args], args.timeout)
        row["t_latred"] = f"{time.perf_counter() - t:.3f}"
        if p is None or p.returncode != 0:
            err = "timeout" if p is None else (p.stderr.strip().splitlines() or [""])[-1]
            row.update(latred="error", error=err[-200:])
            return dict(row, verdict=verdict(row))
        row["latred"] = "ok"
        row.update(check_output(args, inp, out))
        return dict(row, verdict=verdict(row))

    return cases, one, ["family", "n", "seed"]


def outputs(args):
    if args.set not in SETS:
        sys.exit(f"crosscheck: unknown set {args.set}, one of {', '.join(SETS)}")
    cases = []
    for n, q in SETS[args.set]:
        if args.dims and n not in args.dims:
            continue
        for seed in args.seeds:
            inp = instance_path(args.set, n, q, seed)
            out = OUTPUTS / args.set / args.dir / inp.name
            if inp.exists() and out.exists() and out.stat().st_size > 0:
                cases.append((n, q, seed, inp, out))
    if not cases:
        sys.exit(f"crosscheck: no outputs in {OUTPUTS / args.set / args.dir}")

    def one(case):
        n, q, seed, inp, out = case
        row = {"set": args.set, "dir": args.dir, "n": n, "q": q, "seed": seed}
        row.update(check_output(args, inp, out, lll=not args.lattice_only))
        return dict(row, verdict=verdict(row))

    return cases, one, ["set", "dir", "n", "q", "seed"]


def mus(basis):
    """The Gram-Schmidt coefficients of a basis, exactly."""
    stars, mu = [], {}
    for i, b in enumerate(basis):
        v = [Fraction(x) for x in b]
        for j, s in enumerate(stars):
            m = sum(Fraction(x) * y for x, y in zip(b, s)) / sum(y * y for y in s)
            mu[(i, j)] = m
            v = [x - m * y for x, y in zip(v, s)]
        stars.append(v)
    return mu


def classify(ref, other):
    """How two bases of one lattice differ: 'identical', 'ties' when every differing row differs
    by +- another row b_j at an exact tie mu_ij = +-1/2, 'ties and signs' when some rows are also
    negated, and 'other' otherwise."""
    diff = [i for i in range(len(ref)) if ref[i] != other[i]]
    if not diff:
        return "identical"
    mu, kinds = mus(ref), set()
    for i in diff:
        d = tuple(a - b for a, b in zip(ref[i], other[i]))
        if other[i] == tuple(-x for x in ref[i]):
            kinds.add("signs")
        elif any(abs(mu[(i, j)]) == Fraction(1, 2) and d in (ref[j], tuple(-x for x in ref[j]))
                 for j in range(i)):
            kinds.add("ties")
        else:
            return "other"
    return " and ".join(sorted(kinds))


def reference(args):
    sage = shutil.which("sage")
    if not sage:
        sys.exit("crosscheck: reference needs SageMath (sage on the PATH) for NTL")
    work = WORK / "reference"
    work.mkdir(parents=True, exist_ok=True)
    cases = [(f, n, s) for f in REFERENCE_FAMILIES for n in args.dims for s in args.seeds
             if not (f.startswith("ntru") and n % 2)]
    pairs, ok_cases = [], []
    for fam, n, seed in cases:
        name = f"{fam}-n{n}-s{seed}"
        g = run([args.latticegen, "-randseed", seed, *FAMILIES[fam](n)], args.timeout)
        if g is None or g.returncode != 0:
            continue
        (work / f"{name}.lat").write_text(g.stdout)
        pairs.append(name)
        ok_cases.append((fam, n, seed, name))
    files = [str(work / f"{name}{suffix}") for name in pairs for suffix in (".lat", "-ref.lat")]
    build = run(["cargo", "build", "--release", "-q", "-p", "latred", "--example", "reference_lll"],
                args.timeout, cwd=ROOT)
    if build is None or build.returncode != 0:
        sys.exit("crosscheck: cannot build the reference_lll example")
    target = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target"))
    p = run([target / "release" / "examples" / "reference_lll", *files], args.timeout)
    if p is None or p.returncode != 0:
        sys.exit("crosscheck: reference_lll failed: " + ("timeout" if p is None else p.stderr[-200:]))
    files = [str(work / f"{name}{suffix}") for name in pairs for suffix in (".lat", "-ntl.lat")]
    p = run([sage, "-python", HERE / "ntl_lll.py", *files], args.timeout)
    if p is None or p.returncode != 0:
        sys.exit("crosscheck: NTL failed: " + ("timeout" if p is None else p.stderr[-300:]))

    def one(case):
        fam, n, seed, name = case
        inp, ref, ntl = (work / f"{name}{s}.lat" for s in ("", "-ref", "-ntl"))
        row = {"family": fam, "n": n, "seed": seed}
        row["comparison"] = classify(rows(ref.read_text()), rows(ntl.read_text()))
        for who, path in (("ref", ref), ("ntl", ntl)):
            report = xcheck(args, inp, path, ["--exact"])
            row[f"{who}_lll"], row[f"{who}_lattice"] = report.get("lll"), report.get("lattice")
        good = (row["comparison"] != "other"
                and all(row[f"{w}_lll"] in ("certified_d", "certified_mpfr128", "certified_mpfr512",
                                            "exact_true") and row[f"{w}_lattice"] == "same"
                        for w in ("ref", "ntl")))
        return dict(row, verdict="ok" if good else "FAILED")

    return ok_cases, one, ["family", "n", "seed"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    for mode in ("families", "outputs", "reference"):
        p = sub.add_parser(mode)
        default_dims = {"families": "20,40,80,120,160", "outputs": "", "reference": "10,20,30,40,50,60"}
        p.add_argument("--dims", default=default_dims[mode], help="dimensions, such as 20,40 or 20-40")
        p.add_argument("--seeds", default={"reference": "0-2"}.get(mode, "0-4"))
        p.add_argument("--jobs", type=int, default=1,
                       help="cases at a time (latred itself uses every core by default)")
        p.add_argument("--timeout", type=int, default=3600, help="seconds per command")
        p.add_argument("--out", help="CSV file for the results")
        p.add_argument("--xcheck")
        p.add_argument("--fplll")
        p.add_argument("--latticegen")
        if mode == "families":
            p.add_argument("--families", default=",".join(FAMILIES))
            p.add_argument("--latred", help="default: target/release/latred")
            p.add_argument("--latred-args", default="", help='extra arguments, such as "--depth 4"')
        if mode == "outputs":
            p.add_argument("--set", required=True)
            p.add_argument("--dir", required=True, help="subdirectory of bench/out/SET")
            p.add_argument("--lattice-only", action="store_true",
                           help="only the lattice, for tools that do not aim at the LLL conditions")
        if mode != "reference":
            p.add_argument("--no-fixpoint", action="store_true", help="skip fplll's proved LLL")
    args = ap.parse_args()
    args.dims = parse_range(args.dims) if args.dims else []
    args.seeds = parse_range(args.seeds)
    args.xcheck = tool("xcheck", args.xcheck)
    if args.mode != "outputs":
        args.latticegen = tool("latticegen", args.latticegen)
    if args.mode != "reference" and not args.no_fixpoint:
        args.fplll = tool("fplll", args.fplll)
    if args.mode == "families":
        args.families = [f for f in args.families.split(",") if f]
        unknown = [f for f in args.families if f not in FAMILIES]
        if unknown:
            sys.exit(f"crosscheck: unknown families {unknown}, known: {', '.join(FAMILIES)}")
        args.latred = args.latred or str(ROOT / "target" / "release" / "latred")
        args.latred_args = args.latred_args.split()

    cases, one, keys = {"families": families, "outputs": outputs, "reference": reference}[args.mode](args)
    results = []
    with ThreadPoolExecutor(max(1, args.jobs)) as ex:
        for row in ex.map(one, cases):
            results.append(row)
            shown = {k: v for k, v in row.items() if v not in (None, "") and k not in keys}
            print(" ".join(str(row[k]) for k in keys), shown, flush=True)
    if args.out:
        fields = list(dict.fromkeys(k for r in results for k in r))
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(results)
    counts = {}
    for r in results:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    print(f"{len(results)} cases:", ", ".join(f"{v} {k}" for k, v in sorted(counts.items())))
    sys.exit(1 if counts.get("FAILED") else 0)


if __name__ == "__main__":
    main()
