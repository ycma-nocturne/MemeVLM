"""Recompute retrospective MemeQA option-form baselines against the frozen files.

Usage: python3 native_option_audit.py /path/to/MemeVLM
Python 3.9+. The fitted rule sees only option surface features and native train labels.
The first displayed option wins a score tie. No validation or test labels enter fitting.
"""
import argparse
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def cohort(questions, gold):
    keys = {row["id"]: ord(row["answer"]) - ord("A") for row in load_jsonl(gold)}
    return [(row, keys[row["id"]]) for row in load_jsonl(questions) if not row.get("pilot_group", False)]


def features(text):
    text = text.strip()
    return [
        math.log1p(len(text)), math.log1p(len(text.split())),
        float(text[:1].isupper()), float(text.islower()), float(text.endswith(".")),
        float(any(mark in text for mark in ".,;:!?")),
        sum(char.isupper() for char in text) / max(len(text), 1),
        float(any(char.isdigit() for char in text)),
    ]


def option_vectors(options):
    matrix = [features(text) for text in options]
    centers = [sum(col) / len(col) for col in zip(*matrix)]
    scales = [
        math.sqrt(sum((value - mean) ** 2 for value in col) / len(col))
        for col, mean in zip(zip(*matrix), centers)
    ]
    return [
        [(value - mean) / sd if sd > 1e-9 else 0.0 for value, mean, sd in zip(row, centers, scales)]
        for row in matrix
    ]


def dot(left, right):
    return sum(a * b for a, b in zip(left, right))


def fit(rows):
    training = [(option_vectors(row["options"]), label) for row, label in rows]
    weights = [0.0] * 8
    for _ in range(250):
        gradient = [0.03 * w for w in weights]
        for vectors, label in training:
            exp_scores = [math.exp(dot(weights, v)) for v in vectors]
            denominator = sum(exp_scores)
            for index, vector in enumerate(vectors):
                residual = exp_scores[index] / denominator - (index == label)
                for k, value in enumerate(vector):
                    gradient[k] += residual * value / len(training)
        weights = [w - 0.2 * g for w, g in zip(weights, gradient)]
    return weights


def evaluate(rows, weights):
    results = defaultdict(Counter)
    guesses = {}
    for row, label in rows:
        options = row["options"]
        shortest = min(range(len(options)), key=lambda i: len(options[i].strip()))
        vectors = option_vectors(options)
        ranked = max(range(len(options)), key=lambda i: dot(weights, vectors[i]))
        guesses[row["id"]] = (ranked, label)
        for key in ("all", row["question_type"]):
            results[key].update(total=1, shortest_correct=int(shortest == label), ranker_correct=int(ranked == label))
    return dict(results), guesses


def audit(project):
    follow = project / "evidence/memeqa-real-followup-2026-11-25"
    prep = follow / "prepared"
    main = project / "team-handoffs/MemeVLM-Full-2026-11-22/evidence/final-expansion/native"
    cohorts = {"native_train": cohort(prep / "real-train-questions.jsonl", prep / "real-train-gold.jsonl")}
    for label, path in [("selection_dev", prep / "native-dev"), ("primary", main),
                        ("confirmation", follow / "confirmation/prepared")]:
        cohorts[label] = cohort(path / "inputs.jsonl", path / "gold.jsonl")
    weights = fit(cohorts["native_train"])
    out = {"weights": weights}
    for label, rows in cohorts.items():
        out[label], guesses = evaluate(rows, weights)
        if label == "primary":
            primary = guesses
    with gzip.open(follow / "results/compact-results.json.gz", "rt", encoding="utf-8") as stream:
        archive = json.load(stream)
    cells = defaultdict(Counter)
    for index, qid in enumerate(archive["test_ids"]):
        guess, gold = primary[qid]
        cell = cells["ranker_correct" if guess == gold else "ranker_incorrect"]
        for seed in (42, 43, 44):
            for arm in ("baseline", "real"):
                choice = archive["test"][f"{arm}-{seed}"]["choices"][index]
                cell[arm] += int(choice == "ABCD"[gold])
            cell["seed_questions"] += 1
    out["primary_recipe_correct_counts_by_ranker_outcome"] = dict(cells)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.project), indent=2, sort_keys=True))
