"""Regression tests for the calendar replay in §27.5."""
import subprocess
import sys
import unittest
from pathlib import Path

from release_cost import load_cases, score


class ReleaseCostTests(unittest.TestCase):
    def test_recorded_predictions(self):
        cases = load_cases()
        self.assertEqual(len(cases), 24)
        # Correct, unnecessary review, wrong action, missed review.
        self.assertEqual(score(cases, "base"), (10, 13, 0, 1))
        self.assertEqual(score(cases, "adapter"), (14, 0, 5, 5))

    def test_unknown_label_is_not_an_action(self):
        for field in ("gold", "base"):
            case = {"gold": "review", "base": "book"}
            case[field] = "typo"
            with self.assertRaises(ValueError):
                score([case], "base")

    def replay(self, *args):
        script = Path(__file__).with_name("release_cost.py").resolve()
        return subprocess.run([sys.executable, "-I", str(script), *args],
                              cwd=script.parent, capture_output=True, text=True)

    def test_cost_and_reversal(self):
        for args, base, adapter, winner in [
            ([], "23", "60", "base"),
            (["--missed-review", "0.75"], "13.75", "13.75", "tie"),
            (["--missed-review", "0.5"], "13.5", "12.5", "adapter"),
        ]:
            with self.subTest(args=args):
                result = self.replay(*args)
                self.assertEqual(result.returncode, 0, result.stderr)
                rows = [line.split() for line in result.stdout.splitlines()]
                self.assertIn(["base", "10/24", "13", "0", "1", base], rows)
                self.assertIn(["adapter", "14/24", "0", "5", "5", adapter], rows)
                self.assertIn(f"Lowest cost: {winner}", result.stdout)

    def test_just_below_break_even(self):
        result = self.replay("--missed-review", "0.74" + "9" * 30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Lowest cost: adapter", result.stdout)

    def test_invalid_cost(self):
        for value in ("-1", "NaN", "Infinity", "oops", "1e1000000"):
            with self.subTest(value=value):
                self.assertEqual(self.replay("--missed-review", value).returncode, 2)


if __name__ == "__main__":
    unittest.main()
