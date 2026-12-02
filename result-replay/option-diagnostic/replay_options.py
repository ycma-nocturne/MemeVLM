"""Fit the assessment's option-only ranker on native train and evaluate frozen test questions."""
import argparse
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "diagnostics"))
from native_option_audit import cohort, evaluate, fit, load_jsonl


def packaged_test():
    test = HERE.parent.parent / "training/gpu/followup/visual/inputs/test"
    if (test / "inputs.jsonl").is_file():
        return test
    raise ValueError("Supply --test with the native folder containing inputs.jsonl and gold.jsonl")


def fit_and_score(test):
    rows = load_jsonl(HERE / "train-options.jsonl")
    if len(rows) != 256 or len({r["id"] for r in rows}) != 256:
        raise ValueError("Expected the original 256 unique training questions")
    if any(len(r["options"]) != 4 or r["answer"] not in ("A", "B", "C", "D") for r in rows):
        raise ValueError("Each training question must have four options and one native-order answer")
    train = [(r, "ABCD".index(r["answer"])) for r in rows]
    # The exact features, optimizer, parameters and original-index tie handling live in the assessment script.
    weights = fit(train)
    primary = cohort(test / "inputs.jsonl", test / "gold.jsonl")
    if (len(primary), len({r["group_id"] for r, _ in primary}), len({r["id"] for r, _ in primary})) != (816, 134, 816):
        raise ValueError("Expected the non-pilot 816-question, 134-image test cohort")
    results, guesses = evaluate(primary, weights)
    summary = {"train_questions": len(train), "test_questions": len(primary), "test_images": 134,
               "fitted_weights": weights, "test": results}
    return summary, primary, guesses


def replay(test):
    return fit_and_score(test)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", type=Path, help="Directory with frozen native inputs.jsonl and gold.jsonl")
    parser.add_argument("--json", action="store_true", help="Include fitted weights and full per-type counts")
    args = parser.parse_args()
    try:
        result = replay(args.test or packaged_test())
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"error: {error}\n")
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(f"{result['train_questions']} training questions; {result['test_questions']} held-out questions"
              f" on {result['test_images']} images")
        all_rows = result["test"]["all"]
        for label, key in (("Shortest option", "shortest_correct"), ("Fitted option-form ranker", "ranker_correct")):
            correct, n = all_rows[key], all_rows["total"]
            print(f"{label}: {correct}/{n} ({100 * correct / n:.2f}%)")


if __name__ == "__main__":
    main()
