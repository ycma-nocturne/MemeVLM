"""Export de-identified per-item correctness from the complete MemeVLM archive."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

SEEDS = (42, 43, 44)
INITIAL = ["base", *(f"{arm}-{seed}" for arm in ("bilingual", "chinese") for seed in SEEDS)]
FOLLOWUP = [f"{arm}-{seed}" for arm in ("baseline", "real") for seed in SEEDS]


def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def export(project, output):
    handoffs = project / "team-handoffs"
    initial = handoffs / "MemeVLM-Full-2026-11-22/evidence/final-expansion"
    pilot = handoffs / "MemeVLM-Final-2026-11-22/evidence/english-4b/evaluation"
    followup = project / "evidence/memeqa-real-followup-2026-11-25"
    full_results = json.loads((initial / "full-results.json").read_text())
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp:
        staged = Path(tmp) / "project"
        subprocess.run([sys.executable, "-B", str(handoffs / "frozen-4b/make-view.py"), str(staged)], check=True)
        sys.path[:0] = [str(staged / "training/gpu/eval"), str(staged / "code")]
        import materials
        import run_eval
        cases = materials.compile_release(project / "training/bilingual")[0]["test"]
        synthetic = {}
        for arm in INITIAL:
            if arm in ("base", "bilingual-42"):
                directory = pilot
            else:
                directory = initial / "synthetic-runs" / arm
            model_role = "base" if arm == "base" else "adapter"
            ledger = directory / "runs/test" / model_role / "events.jsonl"
            if materials.sha(ledger) != full_results["synthetic_ledgers"][arm]["sha256"]:
                raise ValueError(f"Unexpected synthetic ledger: {arm}")
            _, outcomes = run_eval.read_events(ledger, cases)
            scored = materials.score_rows(cases, outcomes)
            synthetic[arm] = {r["id"]: int(r["score"]["joint_correct"]) for r in scored}
        with (output / "authored.csv").open("w", encoding="utf-8", newline="") as out:
            writer = csv.writer(out, lineterminator="\n")
            writer.writerow(["family", "variant", *INITIAL])
            for case in cases:
                writer.writerow([case["group_id"], case["variant"], *(synthetic[arm][case["id"]] for arm in INITIAL)])

    questions = [row for row in jsonl(initial / "native/inputs.jsonl") if not row["pilot_group"]]
    gold = {row["id"]: row["answer"] for row in jsonl(initial / "native/gold.jsonl")}
    choices = {}
    for arm in INITIAL:
        ledger = initial / "native-runs" / arm / "responses.jsonl"
        if materials.sha(ledger) != full_results["native_ledgers"][arm]["sha256"]:
            raise ValueError(f"Unexpected MemeQA ledger: {arm}")
        choices[arm] = {row["id"]: row["choice"] for row in jsonl(ledger)}
    with gzip.open(followup / "results/compact-results.json.gz", "rt", encoding="utf-8") as source:
        compact = json.load(source)
    if set(compact["test_ids"]) != {q["id"] for q in questions}:
        raise ValueError("The follow-up test questions differ from the primary cohort")
    for arm in FOLLOWUP:
        choices[arm] = dict(zip(compact["test_ids"], compact["test"][arm]["choices"], strict=True))

    image_ids = {}
    with (output / "memeqa.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["question", "image_group", *INITIAL, *FOLLOWUP])
        for q in questions:
            qid = q["id"]
            group = image_ids.setdefault(q["group_id"], len(image_ids) + 1)
            writer.writerow([qid, group, *(int(choices[arm][qid] == gold[qid]) for arm in INITIAL + FOLLOWUP)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("full_project", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.full_project.resolve(), args.output)
