"""Tests of the benchmark harness that need no competitor installed."""

import unittest

from common import SETS, latticegen_command, next_prime, parse_range
from run import parse_blaster_stderr, parse_latred_stderr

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


if __name__ == "__main__":
    unittest.main()
