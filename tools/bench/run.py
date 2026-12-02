"""Run a tool on an instance set and record time, verification and quality, one CSV row each.

    python3 tools/bench/run.py --set S1 --tool fplll --jobs 8 --cpus 0-15
    python3 tools/bench/run.py --set S2 --tool blaster --threads 16 --blas-threads 1 --cpus 0-15
    python3 tools/bench/run.py --set S2 --tool flatter --threads 16 --cpus 0-15 --dims 128,256

How the tools are called:
- fplll: `fplll FILE`, its defaults (LLL with delta = 0.99, eta = 0.51), single-threaded.
- flatter: `flatter FILE OUT` with OMP_NUM_THREADS = threads. From n = 1024 on with
  `-alpha 0.043`, as in [DPS25, Fig. 6] at n = 1024, since flatter returns those bases unchanged
  by default. --flatter-alpha A passes `-alpha A` at every dimension instead.
- blaster: `python src/app.py -i FILE -o OUT -j threads -v`, its defaults (Seysen's reduction,
  segments of 64), with the BLAS thread variables set to --blas-threads. The paper's runs used 1.
  With --depth, deep-LLL of that depth (`--depth D`).
- latred: `latred lll FILE -o OUT -j threads -v`, its defaults (Seysen's reduction, segments
  chosen from the dimension, a final size reduction), with `--depth D` for deep-LLL and --extra for
  other options.

Wall time is measured around the process, user and system time and peak memory come from wait4.
latred is the tree's release build unless LATRED_BIN names another binary. Every output is
checked with `latred verify` against its input. Rows are appended as soon as an instance
finishes, so an interrupted run keeps its results, and --resume skips what is done.

[DPS25] L. Ducas, L. N. Pulles, M. Stevens. Towards a Modern LLL Implementation. ASIACRYPT 2025.
https://eprint.iacr.org/2025/774
"""

import argparse
import csv
import json
import os
import platform
import queue
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (BENCH, OPT, OUTPUTS, RESULTS, ROOT, SEEDS, SETS, bit_length, git_commit, instance_path,
                    machine, machine_tag, parse_range, versions)

BLASTER = BENCH / "src" / "BLASter"
# The latred binary that runs, by default the tree's release build.
LATRED = Path(os.environ.get("LATRED_BIN", ROOT / "target" / "release" / "latred"))
FIELDS = ["date", "machine", "cpu", "set", "n", "q", "seed", "tool", "tool_version", "threads",
          "blas_threads", "cpus", "status", "exit_code", "wall_s", "user_s", "sys_s", "maxrss_mb",
          "lattice_verified", "lll_reduced", "weakly_reduced", "size_reduced", "max_mu",
          "min_lovasz", "lll_certain", "slope", "rhf", "log_potential", "log2_b1", "iterations",
          "t_qr", "t_lll",
          "t_seysen", "t_matmul", "note", "latred_commit", "command"]
BLASTER_TIMES = {"QR-decomp.": "t_qr", "LLL-red.": "t_lll", "Seysen-red.": "t_seysen",
                 "Size-red.": "t_seysen", "Matrix-mul.": "t_matmul"}


def parse_blaster_stderr(text):
    """The iteration count and time breakdown that BLASter prints with -v."""
    out = {}
    m = re.search(r"Iterations: (\d+)", text)
    if m:
        out["iterations"] = int(m.group(1))
    for name, secs in re.findall(r"t_\{(.+?)\s*\}=\s*([0-9.]+)s", text):
        key = BLASTER_TIMES.get(name.strip())
        if key:
            out[key] = float(secs)
    return out


def parse_latred_stderr(text):
    """The iteration count and time breakdown that `latred lll -v` prints as its last JSON line."""
    for line in reversed(text.strip().splitlines()):
        try:
            v = json.loads(line)
        except ValueError:
            continue
        if isinstance(v, dict) and "iterations" in v:
            return {k: v[k] for k in ("iterations", "t_qr", "t_lll", "t_seysen", "t_matmul") if k in v}
    return {}


def tool_command(tool, inst, out, n, threads, depth=0, extra=(), flatter_alpha=None):
    """(command, whether the output is the command's stdout, note)."""
    if tool == "latred":
        cmd = [str(LATRED), "lll", str(inst), "-o", str(out), "-j", str(threads), "-v"]
        if depth:
            cmd += ["--depth", str(depth)]
        return cmd + list(extra), False, " ".join(extra)
    if tool == "fplll":
        return [str(OPT / "bin" / "fplll"), str(inst)], True, ""
    if tool == "flatter":
        cmd, note = [str(OPT / "bin" / "flatter")], ""
        if flatter_alpha:
            cmd += ["-alpha", str(flatter_alpha)]
            note = f"alpha {flatter_alpha}"
        elif n >= 1024:
            cmd += ["-alpha", "0.043"]
            note = "alpha 0.043 as in [DPS25, Fig. 6]"
        return cmd + [str(inst), str(out)], False, note
    if tool == "blaster":
        cmd = [str(BLASTER / "venv" / "bin" / "python"), str(BLASTER / "src" / "app.py"),
               "-i", str(inst), "-o", str(out), "-j", str(threads), "-v"]
        if depth:
            cmd += ["--depth", str(depth)]
        return cmd + list(extra), False, " ".join(extra)
    raise ValueError(tool)


def tool_env(tool, threads, blas_threads):
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(threads)
    if tool == "blaster":
        for k in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
            env[k] = str(blas_threads)
    return env


def run_process(cmd, stdout_path, env, cpus, timeout):
    if cpus and platform.system() == "Linux":
        cmd = ["taskset", "-c", ",".join(map(str, cpus))] + cmd
    out = open(stdout_path, "w") if stdout_path else open(os.devnull, "w")
    with out, tempfile.TemporaryFile(mode="w+") as err:
        t0 = time.perf_counter()
        p = subprocess.Popen(cmd, stdout=out, stderr=err, env=env, start_new_session=True)

        def kill():
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

        timer = threading.Timer(timeout, kill)
        timer.start()
        _, status, ru = os.wait4(p.pid, 0)
        wall = time.perf_counter() - t0
        timer.cancel()
        p.returncode = os.waitstatus_to_exitcode(status)
        err.seek(0)
        stderr = err.read()
    # ru_maxrss is in kilobytes on Linux and in bytes on macOS.
    rss = ru.ru_maxrss / (2**20 if platform.system() == "Darwin" else 2**10)
    return {"exit_code": p.returncode, "wall_s": round(wall, 4), "user_s": round(ru.ru_utime, 4),
            "sys_s": round(ru.ru_stime, 4), "maxrss_mb": round(rss, 1),
            "timed_out": p.returncode < 0 and wall >= timeout, "stderr": stderr}


def pending(tasks, rows):
    """The tasks (n, q, seed) that have no row in `rows`, a CSV of an earlier run. A row matches on
    q too: the S4 families of one dimension and seed differ only in q."""
    done = {(int(r["n"]), r["q"], int(r["seed"])) for r in rows}
    return [t for t in tasks if (t[0], str(t[1]), t[2]) not in done]


def xcheck_lattice(inst, out, cpus):
    """Whether `out` generates the lattice of `inst`, by FLINT (tools/crosscheck/build.sh), for
    inputs that are not q-ary, where `latred verify` cannot tell without the transformation; None
    when xcheck is not built."""
    xcheck = OPT / "bin" / "xcheck"
    if not xcheck.exists():
        return None
    cmd = [str(xcheck), str(inst), str(out), "--no-lll"]
    if cpus and platform.system() == "Linux":
        cmd = ["taskset", "-c", ",".join(map(str, cpus))] + cmd
    r = subprocess.run(cmd, capture_output=True, text=True)
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])["lattice"] == "same"
    except (ValueError, IndexError, KeyError):
        return None


def verify(latred, inst, out, cpus):
    """Checks an output with `latred verify`, on the run's own CPUs so as not to disturb others."""
    cmd = [str(latred), "verify", "--input", str(inst), "--output", str(out)]
    env = dict(os.environ, RAYON_NUM_THREADS=str(max(1, min(len(cpus), 8)) if cpus else 4))
    if cpus and platform.system() == "Linux":
        cmd = ["taskset", "-c", ",".join(map(str, cpus))] + cmd
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if r.returncode == 2 or not r.stdout.strip():
        return {"bad_output": r.stderr.strip()[:200]}
    v = json.loads(r.stdout)
    lll, q = v["lll"], v["quality"]
    lattice = v["lattice"]["verified"]
    if lattice is None:
        lattice = xcheck_lattice(inst, out, cpus)
    return {"lattice_verified": lattice, "lll_reduced": lll["lll_reduced"],
            "weakly_reduced": lll["weakly_reduced"], "size_reduced": lll["size_reduced"],
            "max_mu": lll["max_mu"], "min_lovasz": lll["min_lovasz"],
            "lll_certain": lll.get("certain", ""), "slope": q["slope"],
            "rhf": q["rhf"], "log_potential": q["log_potential"], "log2_b1": q["log2_b1"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", required=True, choices=sorted(SETS))
    ap.add_argument("--tool", required=True, choices=["fplll", "flatter", "blaster", "latred"])
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--blas-threads", type=int, help="BLASter only, default: --threads")
    ap.add_argument("--depth", type=int, default=0, help="BLASter and latred: deep-LLL depth")
    ap.add_argument("--extra", default="", help="BLASter and latred: more options for the tool")
    ap.add_argument("--tag", default="", help="appended to the configuration name, for --extra")
    ap.add_argument("--flatter-alpha", help="flatter only: -alpha at every dimension, instead of "
                    "0.043 from n = 1024 on")
    ap.add_argument("--dims", help="comma-separated subset of the dimensions")
    ap.add_argument("--bits", help="subset of the bit lengths of q, such as 30-40 (S3, S3X)")
    ap.add_argument("--families", help="S4: comma-separated families, such as knapsack,ntru")
    ap.add_argument("--seeds", default=f"{SEEDS[0]}-{SEEDS[-1]}")
    ap.add_argument("--jobs", type=int, default=1, help="instances run at the same time")
    ap.add_argument("--cpus", help="Linux: CPUs to pin to, split among the jobs, e.g. 0-15")
    ap.add_argument("--shared-cpus", action="store_true",
                    help="give every job all of --cpus instead of a share, for busy machines")
    ap.add_argument("--timeout", type=float, default=4 * 3600, help="seconds per instance")
    ap.add_argument("--out", help="CSV file, default bench/results/<date>-<host>-<set>-<config>.csv")
    ap.add_argument("--resume", action="store_true", help="skip instances already in --out")
    ap.add_argument("--latred", default=str(LATRED), help="latred binary used for verification")
    args = ap.parse_args()

    if not os.path.exists(args.latred):
        sys.exit(f"{args.latred} not found: build it with cargo build --release -p latred-cli")
    threads = 1 if args.tool == "fplll" else args.threads
    blas = args.blas_threads if args.blas_threads is not None else threads
    config = (f"{args.tool}-t{threads}" + (f"-b{blas}" if args.tool == "blaster" else "")
              + (f"-d{args.depth}" if args.depth else "")
              + (f"-a{args.flatter_alpha}" if args.flatter_alpha else "") + (f"-{args.tag}" if args.tag else ""))
    if (args.depth or args.extra) and args.tool not in ("blaster", "latred"):
        sys.exit("--depth and --extra are for BLASter and latred")
    if args.flatter_alpha and args.tool != "flatter":
        sys.exit("--flatter-alpha is for flatter")
    extra = shlex.split(args.extra)
    dims = set(parse_range(args.dims)) if args.dims else None
    bits = set(parse_range(args.bits)) if args.bits else None
    families = args.families.split(",") if args.families else None
    tasks = [(n, q, s) for n, q in SETS[args.set] if dims is None or n in dims
             if bits is None or bit_length(q) in bits
             if families is None or re.sub(r"\d+$", "", str(q)) in families
             for s in parse_range(args.seeds)]
    tasks.sort(key=lambda t: -t[0])  # longest first
    date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    csv_path = args.out or str(RESULTS / f"{date}-{machine_tag()}-{args.set}-{config}.csv")
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    if args.resume and os.path.exists(csv_path):
        with open(csv_path) as f:
            tasks = pending(tasks, csv.DictReader(f))

    cpus = parse_range(args.cpus) if args.cpus else []
    if cpus and not args.shared_cpus and len(cpus) < args.jobs * threads:
        sys.exit(f"{len(cpus)} CPUs cannot hold {args.jobs} jobs of {threads} threads")
    slots = queue.Queue()
    for j in range(args.jobs):
        slots.put(cpus if args.shared_cpus else cpus[j * threads:(j + 1) * threads])

    info, ver, commit = machine(), versions(), git_commit()
    tool_version = {"fplll": ver.get("fplll", ""), "flatter": ver.get("flatter", ""),
                    "blaster": f"{ver.get('BLASter', '')}, NumPy BLAS {ver.get('NumPy BLAS', '')}",
                    "latred": commit}[args.tool]
    out_dir = OUTPUTS / args.set / config
    out_dir.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    new_file = not os.path.exists(csv_path)
    csv_file = open(csv_path, "a", newline="")
    writer = csv.DictWriter(csv_file, fieldnames=FIELDS)
    if new_file:
        writer.writeheader()

    def work(task):
        n, q, seed = task
        inst = instance_path(args.set, n, q, seed)
        out = out_dir / inst.name
        cmd, to_stdout, note = tool_command(args.tool, inst, out, n, threads, args.depth, extra,
                                            args.flatter_alpha)
        slot = slots.get()
        try:
            res = run_process(cmd, out if to_stdout else None, tool_env(args.tool, threads, blas),
                              slot, args.timeout)
        finally:
            slots.put(slot)
        row = {k: "" for k in FIELDS}
        row.update(date=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   machine=machine_tag(), cpu=info.get("cpu", ""), set=args.set, n=n, q=q,
                   seed=seed, tool=args.tool, tool_version=tool_version, threads=threads,
                   blas_threads=blas if args.tool == "blaster" else "",
                   cpus=",".join(map(str, slot)), note=note, latred_commit=commit,
                   command=" ".join(cmd))
        row.update({k: res[k] for k in ("exit_code", "wall_s", "user_s", "sys_s", "maxrss_mb")})
        if args.tool == "blaster":
            row.update(parse_blaster_stderr(res["stderr"]))
        elif args.tool == "latred":
            row.update(parse_latred_stderr(res["stderr"]))
        if res["timed_out"]:
            row["status"] = "timeout"
        elif res["exit_code"] != 0 or not out.exists():
            row["status"] = "error"
            row["note"] = (note + " " + res["stderr"].strip().splitlines()[-1][:150]
                           if res["stderr"].strip() else note).strip()
        else:
            v = verify(args.latred, inst, out, slot)
            if "bad_output" in v:
                row["status"], row["note"] = "bad-output", v["bad_output"]
            else:
                row.update(v)
                row["status"] = "ok" if v["lattice_verified"] else "unverified"
        with lock:
            writer.writerow(row)
            csv_file.flush()
            print(f"{args.set} n={n} seed={seed} {config}: {row['status']} {row['wall_s']} s"
                  + (f" slope {row['slope']:.5f}" if row["slope"] != "" else ""), flush=True)

    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        list(ex.map(work, tasks))
    csv_file.close()
    print(f"results in {csv_path}")


if __name__ == "__main__":
    main()
