"""Regression tests for the calendar replay in §27.5."""
import subprocess
import sys
import unittest
from pathlib import Path

from release_cost import POLICIES, load_cases, lowest, score


class ReleaseCostTests(unittest.TestCase):
    def test_recorded_predictions(self):
        cases = load_cases()
        self.assertEqual(len(cases), 24)
        # Correct, unnecessary review, wrong action, missed review.
        self.assertEqual(score(cases, "base"), (10, 13, 0, 1))
        self.assertEqual(score(cases, "adapter"), (14, 0, 5, 5))
        self.assertEqual(score(cases, "always-review"), (6, 18, 0, 0))

    def test_always_review_follows_gold_labels(self):
        cases = [{"gold": "book"}, {"gold": "review"}, {"gold": "cancel"}]
        self.assertEqual(score(cases, "always-review"), (1, 2, 0, 0))

    def test_unknown_label_is_not_an_action(self):
        for field in ("gold", "base"):
            case = {"gold": "review", "base": "book"}
            case[field] = "typo"
            with self.assertRaises(ValueError):
                score([case], "base")
        with self.assertRaises(ValueError):
            score([{"gold": "typo"}], "always-review")

    def test_lowest_lists_every_tie_in_row_order(self):
        self.assertEqual(POLICIES, ("base", "adapter", "always-review"))
        self.assertEqual(lowest({"base": 2, "adapter": 1, "always-review": 1}),
                         ["adapter", "always-review"])
        self.assertEqual(lowest({"base": 1, "adapter": 1, "always-review": 1}),
                         list(POLICIES))

    def replay(self, *args):
        script = Path(__file__).with_name("release_cost.py").resolve()
        return subprocess.run([sys.executable, "-I", str(script), *args],
                              cwd=script.parent, capture_output=True, text=True)

    def test_cost_and_reversal(self):
        for args, base, adapter, review, winners in [
            ([], "23", "60", "18", "always-review"),
            (["--missed-review", "0.75"], "13.75", "13.75", "18", "base, adapter"),
            (["--missed-review", "0.5"], "13.5", "12.5", "18", "adapter"),
            # The adapter ties always-review here, but the base is cheaper.
            (["--missed-review", "1.6"], "14.6", "18", "18", "base"),
            (["--missed-review", "5"], "18", "35", "18", "base, always-review"),
        ]:
            with self.subTest(args=args):
                result = self.replay(*args)
                self.assertEqual(result.returncode, 0, result.stderr)
                lines = result.stdout.splitlines()
                rows = [line.split() for line in lines]
                self.assertIn(["base", "10/24", "13", "0", "1", base], rows)
                self.assertIn(["adapter", "14/24", "0", "5", "5", adapter], rows)
                self.assertIn(["always-review", "6/24", "18", "0", "0", review], rows)
                self.assertEqual(lines[-1], f"Lowest cost: {winners}")

    def test_near_break_even(self):
        for value, winners in [("0.74" + "9" * 30, "adapter"),
                               ("4.99" + "9" * 30, "base"),
                               ("5.00" + "0" * 29 + "1", "always-review")]:
            with self.subTest(value=value):
                result = self.replay("--missed-review", value)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.splitlines()[-1], f"Lowest cost: {winners}")

    def test_invalid_cost(self):
        for value in ("-1", "NaN", "Infinity", "oops", "1e1000000"):
            with self.subTest(value=value):
                self.assertEqual(self.replay("--missed-review", value).returncode, 2)


if __name__ == "__main__":
    unittest.main()
