"""Tests of the cross-check driver. The last ones run xcheck and latred, and are skipped when
tools/crosscheck/build.sh or cargo build --release has not been run.

    python3 -m unittest discover -s tools/crosscheck -p 'test_*.py' -v
"""
import json
import os
import random
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import crosscheck as cc

XCHECK = cc.OPT / "bin" / "xcheck"
LATRED = cc.ROOT / "target" / "release" / "latred"


def write(path, basis):
    Path(path).write_text("[" + "\n".join("[" + " ".join(map(str, r)) + "]" for r in basis) + "\n]\n")


class Parsing(unittest.TestCase):
    def test_rows_are_integers_whatever_the_spacing(self):
        self.assertEqual(cc.rows("[[1 2]\n[3 -4]\n]\n"), cc.rows("[[1  2 ]\r\n[ 3 -4]]"))
        self.assertEqual(cc.rows("[[1 2]\n[3 -4]\n]"), [(1, 2), (3, -4)])
        self.assertNotEqual(cc.rows("[[1 2]\n[3 4]]"), cc.rows("[[1 2]\n[3 5]]"))


class Fixpoint(unittest.TestCase):
    """fixpoint() with a stand-in for fplll that prints a given text and exits with a given code."""

    def run_with(self, text, code=0):
        with tempfile.TemporaryDirectory() as d:
            basis = Path(d) / "b.lat"
            write(basis, [[1, 2], [3, 4]])
            out = Path(d) / "out.txt"
            out.write_text(text)
            fake = Path(d) / "fplll"
            fake.write_text(f"#!{sys.executable}\nimport sys\nsys.stdout.write(open({str(out)!r}).read())\n"
                            f"sys.exit({code})\n")
            fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
            return cc.fixpoint(SimpleNamespace(fplll=str(fake), timeout=60), str(basis))

    def test_spacing_does_not_count_as_a_change(self):
        self.assertEqual(self.run_with("[[1  2 ]\n[3 4 ]\n]\n"), "unchanged")

    def test_a_changed_row_is_reported(self):
        self.assertEqual(self.run_with("[[1 2]\n[3 5]\n]\n"), "changed 1 rows")

    def test_no_output_is_an_error_not_a_fixpoint(self):
        self.assertTrue(self.run_with("").startswith("error"))
        self.assertTrue(self.run_with("[[1 2]\n[3 4]\n]\n", code=1).startswith("error"))


class Classify(unittest.TestCase):
    # mu_10 = <(1, 3), (2, 0)> / |(2, 0)|^2 = 1/2 exactly.
    ref = [(2, 0), (1, 3)]

    def test_identical(self):
        self.assertEqual(cc.classify(self.ref, list(self.ref)), "identical")

    def test_a_tie_resolved_the_other_way(self):
        self.assertEqual(cc.classify(self.ref, [(2, 0), (-1, 3)]), "ties")

    def test_a_negated_vector(self):
        self.assertEqual(cc.classify(self.ref, [(2, 0), (-1, -3)]), "signs")

    def test_anything_else(self):
        self.assertEqual(cc.classify(self.ref, [(2, 0), (1, 4)]), "other")
        # A difference by another row is not a tie when mu is not +-1/2.
        self.assertEqual(cc.classify([(3, 0), (1, 3)], [(3, 0), (-2, 3)]), "other")


class Verdict(unittest.TestCase):
    def test_verdicts(self):
        good = {"latred": "ok", "lll": "certified_d", "lattice": "same", "fixpoint": "unchanged"}
        self.assertEqual(cc.verdict(good), "ok")
        self.assertEqual(cc.verdict(dict(good, lll="uncertified")), "FAILED")
        self.assertEqual(cc.verdict(dict(good, lll="exact_false")), "FAILED")
        self.assertEqual(cc.verdict(dict(good, lattice="different")), "FAILED")
        self.assertEqual(cc.verdict(dict(good, fixpoint="changed 1 rows")), "FAILED")
        self.assertEqual(cc.verdict(dict(good, fixpoint="error: fplll exit 1, 0 rows")), "FAILED")
        self.assertEqual(cc.verdict(dict(good, xcheck_error="timeout")), "FAILED")
        self.assertEqual(cc.verdict({"latred": "error"}), "latred error")
        self.assertEqual(cc.verdict({"lll": "not_checked", "lattice": "same", "fixpoint": "not run"}), "ok")


@unittest.skipUnless(XCHECK.exists() and LATRED.exists(), "needs xcheck and target/release/latred")
class Xcheck(unittest.TestCase):
    """xcheck accepts a correct reduction and rejects broken ones, each for the right reason."""

    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        d = Path(cls.dir.name)
        cls.inp, cls.out, cls.u = d / "in.lat", d / "out.lat", d / "u.lat"
        with open(cls.inp, "w") as f:
            subprocess.run([LATRED, "gen", "qary", "40", "20", "1009", "--seed", "3"], stdout=f, check=True)
        subprocess.run([LATRED, "lll", cls.inp, "-o", cls.out, "--transform", cls.u], check=True,
                       env=dict(os.environ, RAYON_NUM_THREADS="1"))
        cls.basis = cc.rows(cls.out.read_text())

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def check(self, basis, *extra, transform=None):
        path = Path(self.dir.name) / "case.lat"
        write(path, basis)
        args = [XCHECK, self.inp, path, *extra] + (["--transform", transform] if transform else [])
        p = subprocess.run(args, capture_output=True, text=True)
        return p.returncode, json.loads(p.stdout)

    def test_a_correct_reduction(self):
        code, r = self.check(self.basis, "--hnf", transform=self.u)
        self.assertEqual((code, r["lll"], r["lattice"], r["hnf"], r["transform"]),
                         (0, "certified_d", "same", "same", "ok"))

    def test_the_unreduced_input(self):
        code, r = self.check(cc.rows(self.inp.read_text()), "--exact")
        self.assertEqual((code, r["lll"], r["lattice"]), (1, "exact_false", "same"))

    def test_a_sublattice(self):
        b = [list(r) for r in self.basis]
        b[0] = [2 * x for x in b[0]]
        code, r = self.check(b)
        self.assertEqual((code, r["lattice"], r["det_is_q^k"]), (1, "different", False))

    def test_another_lattice(self):
        b = [list(r) for r in self.basis]
        b[5][0] += 1
        code, r = self.check(b)
        self.assertEqual((code, r["lattice"], r["rows_in_input_lattice"]), (1, "different", False))

    def test_a_basis_that_is_not_size_reduced(self):
        b = [list(r) for r in self.basis]
        b[7] = [x + 3 * y for x, y in zip(b[7], b[2])]
        code, r = self.check(b, "--exact")
        self.assertEqual((code, r["lll"], r["lattice"]), (1, "exact_false", "same"))

    def test_a_wrong_transformation(self):
        u = [list(r) for r in cc.rows(self.u.read_text())]
        u[3][4] += 1
        bad = Path(self.dir.name) / "bad-u.lat"
        write(bad, u)
        code, r = self.check(self.basis, transform=bad)
        self.assertEqual((code, r["transform"]), (1, "wrong"))


@unittest.skipUnless(XCHECK.exists(), "needs xcheck")
class XcheckBigModulus(unittest.TestCase):
    """The q-ary check with a modulus beyond a machine word, by congruences and determinant."""

    Q = 2**127 - 1

    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        n, k, q = 12, 6, cls.Q
        rng = random.Random(5)
        basis = [[q if j == i else 0 for j in range(n)] for i in range(k)]
        basis += [[rng.randrange(q) for _ in range(k)] + [int(j == i) for j in range(n - k)]
                  for i in range(n - k)]
        cls.inp = Path(cls.dir.name) / "in.lat"
        write(cls.inp, basis)
        # Another basis of the same lattice, by unimodular row operations.
        b = [list(r) for r in basis]
        for i in range(1, n):
            b[i] = [x + (i % 3 + 1) * y for x, y in zip(b[i], b[i - 1])]
        b[0], b[1] = b[1], [-x for x in b[0]]
        cls.basis = b

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def check(self, basis):
        path = Path(self.dir.name) / "case.lat"
        write(path, basis)
        p = subprocess.run([XCHECK, self.inp, path, "--no-lll"], capture_output=True, text=True)
        return p.returncode, json.loads(p.stdout)

    def test_the_same_lattice(self):
        code, r = self.check(self.basis)
        self.assertEqual((code, r["lattice"], r["lattice_by"], r["q"], r["k"]),
                         (0, "same", "qary", str(self.Q), 6))
        self.assertNotIn("rowspace_mod_q", r)

    def test_a_sublattice(self):
        b = [list(r) for r in self.basis]
        b[3] = [2 * x for x in b[3]]
        code, r = self.check(b)
        self.assertEqual((code, r["lattice"], r["rows_in_input_lattice"], r["det_is_q^k"]),
                         (1, "different", True, False))

    def test_another_lattice(self):
        b = [list(r) for r in self.basis]
        b[5][0] += 1
        code, r = self.check(b)
        self.assertEqual((code, r["lattice"], r["rows_in_input_lattice"]), (1, "different", False))


if __name__ == "__main__":
    unittest.main()
