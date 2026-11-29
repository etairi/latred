"""NTL's exact LLL with delta = 99/100, run through SageMath, for `crosscheck.py reference`.

    sage -python tools/crosscheck/ntl_lll.py INPUT OUTPUT [INPUT OUTPUT ...]

NTL's `LLL(det2, B, a, b)` reduces B with delta = a/b in exact integer arithmetic, with the
algorithm of Cohen's book that latred's `reference::lll` implements. delta is passed as the integers
99 and 100: converting 0.99 to a rational would give the binary value of the double instead.
"""
import re
import sys

from sage.libs.ntl.ntl_mat_ZZ import ntl_mat_ZZ


def main():
    args = sys.argv[1:]
    if not args or len(args) % 2:
        sys.exit("usage: ntl_lll.py INPUT OUTPUT [INPUT OUTPUT ...]")
    for src, dst in zip(args[::2], args[1::2]):
        with open(src) as f:
            rows = [list(map(int, r.split())) for r in re.findall(r"\[([-\d\s]+)\]", f.read())]
        m = ntl_mat_ZZ(len(rows), len(rows[0]), [x for r in rows for x in r])
        m.LLL(a=99, b=100)
        out = [[int(str(m[i, j])) for j in range(m.ncols())] for i in range(m.nrows())]
        with open(dst, "w") as f:
            f.write("[" + "\n".join("[" + " ".join(map(str, r)) + "]" for r in out) + "\n]\n")


if __name__ == "__main__":
    main()
