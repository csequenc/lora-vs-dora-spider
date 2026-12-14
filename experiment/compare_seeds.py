"""Recompute paired outcomes from archived Spider predictions, without a GPU."""

import csv
from math import comb
from pathlib import Path


def exact_mcnemar(wins, losses):
    """Two-sided binomial test conditional on the number of discordant pairs."""
    n = wins + losses
    tail = sum(comb(n, k) for k in range(min(wins, losses) + 1))
    return min(1.0, 2 * tail / (2 ** n))


def flag(value):
    if value not in {"True", "False"}:
        raise ValueError(f"Invalid correctness value {value!r}")
    return value == "True"


def summarize(path):
    examples = {}
    wins = losses = both = 0
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            index = int(row["idx"])
            if index in examples:
                raise ValueError(f"Duplicate example {index} in {path}")
            examples[index] = (row["db_id"], row["question"], row["gold_sql"])
            left, right = flag(row["lora_correct"]), flag(row["dora_correct"])
            wins += left and not right
            losses += right and not left
            both += left and right
    n = len(examples)
    if set(examples) != set(range(300)):
        raise ValueError(f"Expected Spider rows 0 through 299 in {path}")
    return examples, ((wins + both) / n, (losses + both) / n, wins, losses,
                      (n - wins - losses) / n)


def main():
    reference = None
    print("Seed   LoRA     DoRA     LoRA only   DoRA only   Agreement   Exact p")
    for seed in (42, 43, 44):
        path = Path(__file__).with_name(f"per_example_comparison_seed{seed}.csv")
        examples, metrics = summarize(path)
        if reference is not None and examples != reference:
            raise ValueError(f"Seed {seed} uses different evaluation examples")
        reference = examples
        left, right, wins, losses, agreement = metrics
        print(f"{seed:4}   {left:.2%}   {right:.2%}   {wins:9}   {losses:9}   {agreement:9.2%}   "
              f"{exact_mcnemar(wins, losses):.4f}")


if __name__ == "__main__":
    main()
