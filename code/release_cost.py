"""Replay the calendar predictions in §27.5 using illustrative error costs."""
import argparse
import csv
import re
from decimal import Decimal, localcontext
from pathlib import Path

# The third policy sends every message to review; its predictions follow from the gold labels.
POLICIES = ("base", "adapter", "always-review")


def load_cases():
    path = Path(__file__).resolve().parents[1] / "results" / "calendar.csv"
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def score(cases, model):
    labels = {"book", "move", "cancel", "review"}
    correct = unnecessary = wrong = missed = 0
    for case in cases:
        gold = case["gold"]
        prediction = "review" if model == "always-review" else case[model]
        if gold not in labels or prediction not in labels:
            raise ValueError(f"Unknown calendar label in {case}")
        if gold == prediction:
            correct += 1
        elif prediction == "review":
            unnecessary += 1
        elif gold == "review":
            missed += 1
        else:
            wrong += 1
    return correct, unnecessary, wrong, missed


def lowest(costs):
    """Every policy tied at the minimum cost, in row order."""
    least = min(costs.values())
    return [model for model in POLICIES if costs[model] == least]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--missed-review", default="10",
                        help="cost of acting when review was required (plain decimal, default 10)")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9]+(?:\.[0-9]*)?|\.[0-9]+", args.missed_review):
        parser.error("expected a nonnegative decimal such as 0.75")
    price = Decimal(args.missed_review)

    cases = load_cases()
    costs = {}
    print("model          correct  unnecessary  wrong  missed  cost")
    with localcontext() as ctx:
        # Keep all input digits plus room for the sum over the cases.
        ctx.prec = len(args.missed_review) + len(str(len(cases))) + 1
        for model in POLICIES:
            correct, unnecessary, wrong, missed = score(cases, model)
            costs[model] = unnecessary + 2 * wrong + price * missed
            accuracy = f"{correct}/{len(cases)}"
            shown = format(costs[model].normalize(), "f")
            print(f"{model:14} {accuracy:>7} {unnecessary:12} {wrong:6} {missed:7}  {shown}")
        winners = lowest(costs)
    print(f"Lowest cost: {', '.join(winners)}")


if __name__ == "__main__":
    main()
