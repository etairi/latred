"""Tests of the benchmark harness that need no competitor installed."""

import re
import unittest

from common import SETS, bit_length, instance_path, is_prime, latticegen_command, next_prime, parse_range, scramble
from run import parse_blaster_stderr, parse_latred_stderr, pending, tool_command

# What BLASter prints with -v, from its README at commit a3ce954.
BLASTER_STDERR = """E[∥b₁∥] ~ 393.44 < 631 (GH: λ₁ ~ 68.77)
........
Iterations: 8
t_{QR-decomp. }=     0.006s
t_{LLL-red.   }=     0.041s
t_{Seysen-red.}=     0.013s
t_{Matrix-mul.}=     0.007s
"""


class TestHarness(unittest.TestCase):
    def test_instance_sets_follow_the_paper(self):
        # [DPS25, Sec. 5.2]: n = 48, 64, ..., 240 and q the smallest prime above 2^(n/8).
        s1 = SETS["S1"]
        self.assertEqual([n for n, _ in s1], list(range(48, 241, 16)))
        self.assertEqual(s1[0], (48, 67))
        self.assertEqual(dict(s1)[128], 65537)
        # [DPS25, Sec. 5.3].
        self.assertEqual(SETS["S2"], [(128, 631), (256, 829561), (512, 968665207), (1024, 968665207)])

    def test_extended_sets(self):
        self.assertEqual(SETS["S2X"], [(2048, 968665207)])
        self.assertEqual(SETS["S2Y"], [(2048, 4563402761)])
        self.assertTrue(is_prime(4563402761))
        self.assertGreater(4563402761, 2 ** 32)

    def test_s3(self):
        self.assertEqual(len(SETS["S3"]), 32 * 55)
        self.assertEqual(SETS["S3"][0], (16, 1021))
        self.assertEqual(SETS["S3"][-1], (512, 2 ** 64 - 59))
        self.assertTrue(all(q.bit_length() == b for (n, q), b in zip(SETS["S3"][:55], range(10, 65))))
        self.assertEqual(SETS["S3X"][0], (1024, 1021))
        # Miller-Rabin against trial division on small numbers, and on known primes.
        trial = [n for n in range(3000) if n > 1 and all(n % d for d in range(2, int(n ** 0.5) + 1))]
        self.assertEqual([n for n in range(3000) if is_prime(n)], trial)
        self.assertTrue(is_prime(2 ** 61 - 1) and not is_prime(2 ** 61 + 1))

    def test_s4_families(self):
        self.assertIn((128, "knapsack62"), SETS["S4"])
        self.assertIn((512, "ntru128"), SETS["S4"])
        self.assertEqual(len(SETS["S4"]), 36)
        self.assertEqual(latticegen_command(64, "scrambled128", 2)[3:], ["u", "64", "16"])
        self.assertEqual(latticegen_command(128, "knapsack62", 3)[1:], ["-randseed", "3", "r", "128", "62"])
        self.assertEqual(latticegen_command(256, "uniform32", 0)[3:], ["u", "256", "32"])
        self.assertEqual(latticegen_command(512, "ntru60", 1)[3:], ["n", "256", "60", "b"])
        self.assertEqual(instance_path("S4", 128, "knapsack62", 3).name, "n128_knapsack62_s3.lat")
        self.assertEqual(instance_path("S2", 128, 631, 0).name, "n128_q631_s0.lat")
        self.assertEqual((bit_length("ntru60"), bit_length(631)), (60, 10))

    def test_scramble(self):
        text = "[[1 0 0]\n[0 1 0]\n[0 0 1]\n]\n"
        out = scramble(text, 40, 7)
        self.assertEqual(out, scramble(text, 40, 7))
        rows = [[int(x) for x in r.split()] for r in re.findall(r"\[([^\[\]]+)\]", out)]
        self.assertEqual(len(rows), 3)
        self.assertGreaterEqual(max(abs(x) for r in rows for x in r).bit_length(), 40)
        # Unimodular: the determinant stays 1 up to sign, by exact elimination over Fractions.
        from fractions import Fraction
        m = [[Fraction(x) for x in r] for r in rows]
        det = Fraction(1)
        for k in range(3):
            p = next(i for i in range(k, 3) if m[i][k] != 0)
            if p != k:
                m[k], m[p] = m[p], m[k]
                det = -det
            det *= m[k][k]
            for i in range(k + 1, 3):
                f = m[i][k] / m[k][k]
                m[i] = [a - f * b for a, b in zip(m[i], m[k])]
        self.assertEqual(abs(det), 1)

    def test_flatter_alpha(self):
        alpha = lambda cmd: cmd[cmd.index("-alpha") + 1] if "-alpha" in cmd else None
        self.assertIsNone(alpha(tool_command("flatter", "in", "out", 512, 8)[0]))
        self.assertEqual(alpha(tool_command("flatter", "in", "out", 1024, 8)[0]), "0.043")
        cmd, _, note = tool_command("flatter", "in", "out", 2048, 8, flatter_alpha="0.0313")
        self.assertEqual((alpha(cmd), note), ("0.0313", "alpha 0.0313"))
        self.assertEqual(alpha(tool_command("flatter", "in", "out", 128, 8, flatter_alpha="0.05")[0]), "0.05")

    def test_latticegen_command(self):
        cmd = latticegen_command(128, 631, 3)
        self.assertEqual(cmd[1:], ["-randseed", "3", "q", "128", "64", "631", "q"])

    def test_next_prime_and_ranges(self):
        self.assertEqual(next_prime(64), 67)
        self.assertEqual(next_prime(2**16), 65537)
        self.assertEqual(parse_range("0-3,7"), [0, 1, 2, 3, 7])

    def test_latred_output_parsing(self):
        stderr = 'warning\n{"iterations": 14, "t_qr": 0.5, "t_lll": 0.25, "t_seysen": 0.125, "t_matmul": 1.0, "threads": 4}\n'
        self.assertEqual(parse_latred_stderr(stderr),
                         {"iterations": 14, "t_qr": 0.5, "t_lll": 0.25, "t_seysen": 0.125, "t_matmul": 1.0})
        self.assertEqual(parse_latred_stderr("latred: insufficient precision\n"), {})

    def test_blaster_output_parsing(self):
        self.assertEqual(parse_blaster_stderr(BLASTER_STDERR), {
            "iterations": 8, "t_qr": 0.006, "t_lll": 0.041, "t_seysen": 0.013, "t_matmul": 0.007})

    def test_resume_tells_families_apart(self):
        # S4 rows of one dimension and seed differ only in the family, S1 to S3 rows in q.
        tasks = [(512, "ntru62", 0), (512, "ntru128", 0), (256, 829561, 1), (256, 829561, 2)]
        rows = [{"n": "512", "q": "ntru62", "seed": "0"}, {"n": "256", "q": "829561", "seed": "1"}]
        self.assertEqual(pending(tasks, rows), [(512, "ntru128", 0), (256, 829561, 2)])


if __name__ == "__main__":
    unittest.main()
