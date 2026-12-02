"""Replay the English held-out ledgers and an exploratory full-image OCR baseline.

Run: python3 meme_synthetic_audit_submit.py /path/to/MemeVLM [--no-ocr]
Python 3.9+; OCR requires the Tesseract executable and English trained data.
The reference OCR run used Tesseract 5.5.4 with page segmentation mode 11.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import subprocess


def _syn_hash(obj):
    encoded = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _syn_check_file(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return data


def _syn_cases(pairs):
    """Mirror materials.pair_cases. The caller verifies the entire frozen test-case hash."""
    test = sorted((f for f in pairs if f["split"] == "test"),
                  key=lambda f: _syn_hash([6000, "test", f["group_id"]]))
    cases = []
    for rank, family in enumerate(test):
        group = family["group_id"]
        variants = family["variants"]
        options = family["options"]
        # The released benchmark itself uses gold to set balanced option positions.
        # Only the rendered prompt crosses the boundary into the OCR predictor.
        orig_pos = rank % 4
        edit_pos = (orig_pos + 1 + (rank // 4) % 3) % 4
        reserved = {orig_pos: variants["original"]["relation"], edit_pos: variants["edited"]["relation"]}
        fillers = sorted(set(options) - set(reserved.values()), key=lambda s: _syn_hash([6000, group, s]))
        fillers = iter(fillers)
        order = [reserved[i] if i in reserved else next(fillers) for i in range(4)]
        choices = [{"label": label, "semantic_id": s, "text": options[s]} for label, s in zip("ABCD", order)]
        lines = "\n".join(f"{c['label']}. {c['text']}" for c in choices)
        prompt = (f"Inspect the image. Answer the cue question: {family['cue_question']}\n"
                  "Which option best explains the relation between the setup and the punchline?\n"
                  f"{lines}\n"
                  'Return one JSON object with exactly three keys. Set "cue" to "yes" or "no", '
                  '"relation" to "A", "B", "C", or "D", and "explanation" to one short sentence.')
        for variant in ("original", "edited", "sham"):
            image = variants[variant]
            case = {"id": f"{group}/{variant}", "group_id": group, "split": "test", "variant": variant,
                    "image": image["image"], "image_sha256": image["image_sha256"], "prompt": prompt,
                    "options": choices, "gold": {"cue_answers": [image["cue"]], "relation_answers": [image["relation"]]}}
            case["input_sha256"] = _syn_hash(case)
            cases.append(case)
    return cases


def _syn_predict(prompt, pixels, repeated_options):
    """Take only visible prompt text, a PNG byte string, and training-derived distractor texts."""
    transcript = subprocess.run(["tesseract", "stdin", "stdout", "-l", "eng", "--psm", "11"],
                                input=pixels, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    tokens = lambda text: re.findall(r"[a-z0-9]+", text.lower())
    query = re.search(r'Does the image display the wording "([^"\n]+)"\?', prompt).group(1)
    options = [(label, text) for label, text in re.findall(r"^([ABCD])\. (.+)$", prompt, re.MULTILINE)
               if text not in repeated_options]
    if len(options) != 2:
        raise ValueError("Expected two family-specific choices after discarding the training templates")
    quoted = tokens(query)
    words = set(quoted)
    # The stable sort breaks overlap ties in the displayed order, A through D.
    options.sort(key=lambda option: -len(words.intersection(tokens(option[1]))))
    read = " " + " ".join(tokens(transcript.stdout.decode("utf-8"))) + " "
    present = " " + " ".join(quoted) + " " in read
    label = options[0 if present else 1][0]
    return {"cue": "yes" if present else "no", "relation": label,
            "explanation": "Matched the quoted wording against the OCR transcript."}


def _syn_score(cases, predictions, target_sentences):
    family_hits = defaultdict(list)
    cues = relations = joint = generic_errors = exact = 0
    wrong_cues = []
    for case in cases:
        key = case["id"]
        pred = predictions[key]
        if (set(pred) != {"cue", "relation", "explanation"} or pred["cue"] not in ("yes", "no")
                or pred["relation"] not in ("A", "B", "C", "D") or not pred["explanation"].strip()):
            raise ValueError(f"Invalid response in frozen synthetic ledger: {key}")
        sem = next(o["semantic_id"] for o in case["options"] if o["label"] == pred["relation"])
        cc = pred["cue"] in case["gold"]["cue_answers"]
        rc = sem in case["gold"]["relation_answers"]
        cues += cc
        relations += rc
        joint += cc and rc
        family_hits[case["group_id"]].append(cc and rc)
        generic_errors += sem in ("caption_repeated", "unrelated")
        exact += pred["explanation"] == target_sentences[key]
        if not cc:
            wrong_cues.append(key)
    return {"responses": len(cases), "cue_correct": cues, "relation_correct": relations, "joint_correct": joint,
            "families": len(family_hits), "strict_triples": sum(all(x) for x in family_hits.values()),
            "generic_distractor_errors": generic_errors, "exact_visible_outcome_sentences": exact,
            "incorrect_cue_case_ids": sorted(wrong_cues)}


def audit_synthetic(project: Path, include_ocr: bool = True) -> dict:
    project = Path(project)
    corpus = project / "training/bilingual"
    handoff = project / "team-handoffs"
    pilot = handoff / "MemeVLM-Final-2026-11-22/evidence/english-4b/evaluation"
    expansion = handoff / "MemeVLM-Full-2026-11-22/evidence/final-expansion"
    freeze = json.loads((pilot / "freeze.json").read_text())
    pairs = [json.loads(line) for line in _syn_check_file(corpus / "pairs.jsonl",
                                                         freeze["sources"]["pairs.jsonl"]).splitlines()]
    cases = _syn_cases(pairs)
    if _syn_hash(cases) != freeze["cases"]["test"]["sha256"]:
        raise ValueError("Reconstructed cases differ from the frozen English test inputs")
    targets = {f"{f['group_id']}/{v}": data["explanation"] for f in pairs for v, data in f["variants"].items()}
    frozen_ledgers = json.loads((expansion / "full-results.json").read_text())["synthetic_ledgers"]
    models = {}
    by_id = {c["id"]: c for c in cases}
    for arm, receipt in sorted(frozen_ledgers.items()):
        if arm == "base":
            path = pilot / "runs/test/base/events.jsonl"
        elif arm == "bilingual-42":
            path = pilot / "runs/test/adapter/events.jsonl"
        else:
            path = expansion / "synthetic-runs" / arm / "runs/test/adapter/events.jsonl"
        predictions = {}
        for line in _syn_check_file(path, receipt["sha256"]).splitlines():
            event = json.loads(line)
            if event["event"] != "outcome":
                continue
            key = event["case_id"]
            if (key in predictions or event["input_sha256"] != by_id[key]["input_sha256"]
                    or event["status"] != "ok" or event["finish_reason"] != "stop"):
                raise ValueError(f"Unexpected frozen outcome: {arm}/{key}")
            predictions[key] = json.loads(event["text"])
        if predictions.keys() != by_id.keys():
            raise ValueError(f"Incomplete response ledger: {arm}")
        models[arm] = _syn_score(cases, predictions, targets)
    train = [f for f in pairs if f["split"] == "train"]
    appearances = Counter(text for f in train for text in set(f["options"].values()))
    repeated = {text for text, n in appearances.items() if n == len(train)}
    output = {"frozen_test_case_sha256": _syn_hash(cases), "training_families": len(train),
              "choices_appearing_in_every_training_family": sorted(repeated), "models": models}
    if include_ocr:
        def predict_case(case):
            pixels = _syn_check_file(corpus / case["image"], case["image_sha256"])
            return case["id"], _syn_predict(case["prompt"], pixels, repeated)

        with ThreadPoolExecutor(max_workers=4) as workers:
            predictions = dict(workers.map(predict_case, cases))
        version = subprocess.check_output(["tesseract", "--version"], text=True).splitlines()[0]
        output["full_image_ocr"] = {"tesseract": version, "psm": 11, **_syn_score(cases, predictions, targets)}
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--no-ocr", action="store_true")
    args = parser.parse_args()
    print(json.dumps(audit_synthetic(args.project, not args.no_ocr), ensure_ascii=False, indent=2))
