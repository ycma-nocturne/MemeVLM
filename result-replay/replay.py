"""Recompute the three main reported contrasts from paired item-level scores."""
import argparse
import csv
import json
from pathlib import Path
import random

SEEDS = (42, 43, 44)
DRAWS = 10_000
BOOTSTRAP_SEED = 6000
HERE = Path(__file__).resolve().parent


def load_scores(filename, group_column, item_column):
    groups = {}
    seen = set()
    with (HERE / filename).open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            group = row.pop(group_column)
            item = row.pop(item_column)
            key = (group, item) if group_column == "family" else item
            if key in seen or any(v not in ("0", "1") for v in row.values()):
                raise ValueError(f"{filename}: repeated item or invalid score at {key}")
            seen.add(key)
            groups.setdefault(group, {})[item] = {arm: int(bit) for arm, bit in row.items()}
    return groups


def contrast(groups, candidate, control, strict_triple=False):
    arms = [f"{name}-{seed}" for name in (candidate, control) for seed in SEEDS]
    totals = {arm: 0 for arm in arms}
    clusters = []
    for group, items in groups.items():
        if strict_triple and items.keys() != {"original", "edited", "sham"}:
            raise ValueError(f"{group}: expected one original, target and sham")
        cluster_size = 1 if strict_triple else len(items)
        correct = {}
        for arm in arms:
            hits = sum(scores[arm] for scores in items.values())
            correct[arm] = int(hits == 3) if strict_triple else hits
            totals[arm] += correct[arm]
        net = sum(correct[f"{candidate}-{seed}"] - correct[f"{control}-{seed}"] for seed in SEEDS)
        clusters.append((cluster_size, net))

    n = sum(size for size, net in clusters)
    rng = random.Random(BOOTSTRAP_SEED)
    samples = []
    for _ in range(DRAWS):
        draw = rng.choices(clusters, k=len(clusters))
        sizes, changes = zip(*draw)
        samples.append(100 * sum(changes) / (len(SEEDS) * sum(sizes)))
    samples.sort()

    def arm_result(name):
        counts = [totals[f"{name}-{seed}"] for seed in SEEDS]
        return {"arm": name, "correct_by_seed": counts, "mean_accuracy_pct": 100 * sum(counts) / (len(SEEDS) * n)}

    a, b = arm_result(candidate), arm_result(control)
    return {
        "groups": len(clusters), "denominator_per_seed": n, "candidate": a, "control": b,
        "difference_pp": a["mean_accuracy_pct"] - b["mean_accuracy_pct"],
        "paired_ci95_pp": [samples[int(q * (DRAWS - 1))] for q in (0.025, 0.975)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="write full-precision results as JSON")
    args = parser.parse_args()
    authored = load_scores("authored.csv", "family", "variant")
    memeqa = load_scores("memeqa.csv", "image_group", "question")
    if len(authored) != 32 or len(memeqa) != 134 or sum(map(len, memeqa.values())) != 816:
        raise ValueError("The included rows do not cover the report cohorts")
    results = {
        "authored_relation_selection": contrast(authored, "bilingual", "chinese", strict_triple=True),
        "direct_transfer_to_memeqa": contrast(memeqa, "bilingual", "chinese"),
        "native_supervision_on_memeqa": contrast(memeqa, "real", "baseline"),
    }
    if args.json:
        print(json.dumps({"training_seeds": SEEDS, "bootstrap_seed": BOOTSTRAP_SEED, "draws": DRAWS,
                          "contrasts": results}, indent=2))
        return
    for label, result in results.items():
        print(f"{label} ({result['groups']} clusters, denominator {result['denominator_per_seed']} per seed)")
        for role in ("candidate", "control"):
            arm = result[role]
            print(f"  {arm['arm']}: {arm['mean_accuracy_pct']:.2f}%, correct in seeds 42/43/44: {arm['correct_by_seed']}")
        low, high = result["paired_ci95_pp"]
        print(f"  Difference: {result['difference_pp']:+.2f} pp, paired 95% CI [{low:.2f}, {high:.2f}]")


if __name__ == "__main__":
    main()
