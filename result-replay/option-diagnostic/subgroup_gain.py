"""Compare paired native-supervision gains by the option-form ranker's test outcome."""
import argparse
import json
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from replay_options import fit_and_score, packaged_test
from replay import BOOTSTRAP_SEED, DRAWS, SEEDS, load_scores


OUTCOMES = ("ranker_correct", "ranker_incorrect")


def rates(n, matched, native):
    denominator = n * len(SEEDS)
    return [100 * value / denominator for value in (matched, native, native - matched)]


def compute(test, row_path):
    _, primary, guesses = fit_and_score(test)
    image_by_id = {case["id"]: case["group_id"] for case, _ in primary}
    groups = load_scores(row_path.resolve(), "image_group", "question")
    ids = {qid for questions in groups.values() for qid in questions}
    if ids != set(image_by_id) or len(groups) != 134:
        raise ValueError("Replay scores must cover the same 816 native IDs and 134 image groups")

    # One row per image, with question count and two across-seed hit counts for each stratum.
    counts_by_image = {}
    totals = {}
    for group, questions in groups.items():
        images = {image_by_id[qid] for qid in questions}
        if len(images) != 1 or not images.isdisjoint(counts_by_image):
            raise ValueError(f"Replay group {group} disagrees with the native image partition")
        counts = []
        for outcome in OUTCOMES:
            members = [q for q in questions if (guesses[q][0] == guesses[q][1]) == (outcome == "ranker_correct")]
            total = totals.setdefault(outcome, {"questions": 0, "images": 0,
                                                "baseline": [0] * len(SEEDS), "real": [0] * len(SEEDS)})
            total["questions"] += len(members)
            total["images"] += int(bool(members))
            counts.append(len(members))
            for arm in ("baseline", "real"):
                hits = [sum(questions[q][f"{arm}-{seed}"] for q in members) for seed in SEEDS]
                total[arm] = [a + b for a, b in zip(total[arm], hits)]
                counts.append(sum(hits))
        counts_by_image[images.pop()] = counts
    clusters = [counts_by_image[image] for image in dict.fromkeys(image_by_id.values())]
    if [totals[outcome]["questions"] for outcome in OUTCOMES] != [498, 318]:
        raise ValueError("The frozen ranker must split this cohort into 498 correct and 318 incorrect")

    metrics = ("matched_accuracy_pct", "native_accuracy_pct", "native_minus_matched_pp")
    samples = {outcome: {name: [] for name in metrics} for outcome in OUTCOMES}
    interactions = []
    rng = random.Random(BOOTSTRAP_SEED)
    for _ in range(DRAWS):
        sums = [sum(column) for column in zip(*rng.choices(clusters, k=len(clusters)))]
        if not sums[0] or not sums[3]:
            raise ValueError("An image-bootstrap draw contained no questions in one outcome stratum")
        correct, incorrect = rates(*sums[:3]), rates(*sums[3:])
        for outcome, values in zip(OUTCOMES, (correct, incorrect)):
            for name, value in zip(metrics, values):
                samples[outcome][name].append(value)
        interactions.append(incorrect[2] - correct[2])

    def interval(values):
        values.sort()
        return [values[int(q * (len(values) - 1))] for q in (0.025, 0.975)]

    for outcome, total in totals.items():
        values = rates(total["questions"], sum(total["baseline"]), sum(total["real"]))
        total["across_seed_denominator"] = total["questions"] * len(SEEDS)
        for name, value in zip(metrics, values):
            total[name] = {"estimate": value, "ci95": interval(samples[outcome][name])}
    gain_gap = totals["ranker_incorrect"]["native_minus_matched_pp"]["estimate"]
    gain_gap -= totals["ranker_correct"]["native_minus_matched_pp"]["estimate"]
    return {"seeds": SEEDS, "images": len(clusters), "draws": DRAWS, "bootstrap_seed": BOOTSTRAP_SEED,
            "outcomes": totals, "gain_incorrect_minus_correct_pp": {"estimate": gain_gap, "ci95": interval(interactions)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", type=Path, help="Frozen native test inputs and gold directory")
    parser.add_argument("--rows", type=Path, default=HERE.parent / "memeqa.csv", help="Paired item-level replay scores")
    parser.add_argument("--json", action="store_true", help="Include per-seed counts and all bootstrap intervals")
    args = parser.parse_args()
    try:
        result = compute(args.test or packaged_test(), args.rows)
    except (KeyError, OSError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")
    if args.json:
        print(json.dumps(result, indent=2))
        return
    print("Retrospective option-form ranker subgroups (seeds 42/43/44)")
    for label, total in result["outcomes"].items():
        gain = total["native_minus_matched_pp"]
        low, high = gain["ci95"]
        print(f"{label} ({total['questions']} questions on {total['images']} images): "
              f"matched {total['matched_accuracy_pct']['estimate']:.2f}%, "
              f"native {total['native_accuracy_pct']['estimate']:.2f}%, "
              f"gain {gain['estimate']:+.2f} pp [{low:.2f}, {high:.2f}]")
    diff = result["gain_incorrect_minus_correct_pp"]
    low, high = diff["ci95"]
    print(f"Gain difference (ranker incorrect minus correct): {diff['estimate']:+.2f} pp [{low:.2f}, {high:.2f}]")


if __name__ == "__main__":
    main()
