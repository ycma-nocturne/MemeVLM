"""Freeze combined and inherited checkpoints, then apply the pinned MemeQA policy."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
import sys

ARMS = ("real", "batch4", "combined")
SEEDS = (42, 43, 44)
STEPS = (50, 100, 150, 193)
HOLDOUT_MANIFEST = "410011f7f9aa6253165d876805904971f1b97d209c8cfec07ec5433073164942"
# The input tables include the image identifiers and pixel-file hashes. Regenerating
# a preparation script may change its manifest metadata without changing these rows.
EVALUATION_TABLES = {
    "dev": {"inputs_sha256": "b0ce93060882493fea705fd597224080edf59fcccc27d332afa8eac8646c732b",
            "gold_sha256": "8545223516a43e305536c647df06652e4302efb61787b38407cb4f36d8f99c68"},
    "holdout": {"inputs_sha256": "a6a2d1ab10827a4d84e94711112943664b6cd5917d9de46863bbb81e1d91c198",
                "gold_sha256": "e40cd0f0462afb89a560ee04b50f3c2e8968e171e73096d025df2877d2f521cc"},
}
REAL_DATASET = "018f1f21f6d5df0fbe2db50bcad98d97eb3d52137291b615985bd96a6b88035c"
REFERENCES = {
    "real": ("", "eb88e6832c4ee54745fad716d487f1dde5973bc1574a268b29e750fdbfc99553"),
    "batch4": ("ablations", "a87200ec1c0d4eb247f30570afcd526e09f2c5a2814de9d3a60aad43b563427a"),
}


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def verify_input_table(directory, expected_manifest):
    manifest_path = directory / "manifest.json"
    if digest(manifest_path) != expected_manifest:
        raise ValueError("Evaluation manifest differs from its freeze")
    manifest = read(manifest_path)
    hashes = {"manifest_sha256": expected_manifest, "inputs_sha256": digest(directory / "inputs.jsonl"),
              "gold_sha256": digest(directory / "gold.jsonl")}
    if any(hashes[key] != manifest[key] for key in ("inputs_sha256", "gold_sha256")):
        raise ValueError("Question or answer bytes differ from the manifest")
    questions, answers = rows(directory / "inputs.jsonl"), rows(directory / "gold.jsonl")
    ids = {row["id"] for row in questions}
    gold = {row["id"]: row["answer"] for row in answers}
    if len(questions) != len(ids) or len(answers) != len(ids) or ids != gold.keys():
        raise ValueError("Question and answer IDs differ")
    sizes = len(questions), len({row["group_id"] for row in questions})
    if sizes != (manifest["n_questions"], manifest["n_images"]):
        raise ValueError("Question or image census differs from the manifest")
    return {**hashes, "questions": sizes[0], "images": sizes[1]}, gold


def checkpoint_scores(source, arm, steps, dev, gold, data_receipt_sha):
    per_seed = {}
    for seed in SEEDS:
        name = f"{arm}-{seed}"
        record = source / "runs" / name / "run-receipt.json"
        receipt = read(record)
        if data_receipt_sha is not None and (
            receipt["data_selection_sha256"] != data_receipt_sha or receipt["dataset_sha256"] != REAL_DATASET
            or (receipt["arm"], receipt["seed"]) != (arm, seed)
        ):
            raise ValueError(f"Training run or data receipt differs: {name}")
        if tuple(receipt["checkpoint_steps"]) != steps:
            raise ValueError(f"Checkpoint schedule changed: {name}")
        per_seed[str(seed)] = results = []
        for step in steps:
            directory = source / "dev-runs" / name / str(step)
            binding_path, ledger = directory / "binding.json", directory / "responses.jsonl"
            binding, completion = read(binding_path), read(directory / "completion.json")
            expected = {"arm": arm, "seed": seed, "step": step, "split": "dev", "inputs_sha256": dev["inputs_sha256"],
                        "manifest_sha256": dev["manifest_sha256"], "training_receipt_sha256": digest(record)}
            if data_receipt_sha is not None:
                checkpoint = receipt["checkpoints"][str(step)]
                expected["adapter"] = {"adapter_model.safetensors": checkpoint["adapter_sha256"],
                                       "adapter_config.json": checkpoint["adapter_config_sha256"]}
            if any(binding[key] != value for key, value in expected.items()):
                raise ValueError(f"Development output differs from frozen inputs: {name}/{step}")
            if digest(ledger) != completion["ledger_sha256"] or digest(binding_path) != completion["binding_sha256"]:
                raise ValueError(f"Development ledger differs from its receipt: {name}/{step}")
            predictions = rows(ledger)
            if len(predictions) != len(gold) or {row["id"] for row in predictions} != gold.keys():
                raise ValueError(f"Development prediction IDs changed: {name}/{step}")
            results.append({"step": step, "correct": sum(row["choice"] == gold[row["id"]] for row in predictions),
                            "adapter": binding["adapter"], "ledger_sha256": completion["ledger_sha256"],
                            "binding_sha256": completion["binding_sha256"]})
    winners = {seed: max(records, key=lambda row: (row["correct"], -row["step"])) for seed, records in per_seed.items()}
    return per_seed, winners


def select(work, *, current=False):
    output = work / "confirmation"
    holdout_manifest = digest(output / "prepared/manifest.json") if current else HOLDOUT_MANIFEST
    held, _ = verify_input_table(output / "prepared", holdout_manifest)
    data_path = work / "prepared/selection-receipt.json"
    data_selection = read(data_path)
    dev, gold = verify_input_table(work / "prepared/native-dev", data_selection["native_dev_manifest_sha256"])
    if (held["questions"], held["images"], len(gold)) != (433, 77, 96):
        raise ValueError("Unexpected cohort dimensions")
    data_receipt_sha = digest(data_path) if current else None
    if current:
        for name, table in (("dev", dev), ("holdout", held)):
            if any(table[key] != sha for key, sha in EVALUATION_TABLES[name].items()):
                raise ValueError(f"Original {name} input or gold bytes changed")
        if data_selection["real_mix_dataset_sha256"] != REAL_DATASET:
            raise ValueError("Original real-meme training corpus changed")

    selected, sources = {}, {}
    for arm, (relative, signature) in REFERENCES.items():
        source = work / relative
        path = source / "selection.json"
        if not current and digest(path) != signature:
            raise ValueError(f"Inherited checkpoint selection changed: {arm}")
        inherited = read(path)
        selected[arm] = inherited["checkpoints"][arm]
        if current:
            if any(dev[key] != inherited["dev"][key] for key in ("manifest_sha256", "inputs_sha256", "gold_sha256")):
                raise ValueError(f"Inherited selection refers to different development data: {arm}")
            steps = (25, 50, 75, 97) if arm == "real" else STEPS
            scores, winners = checkpoint_scores(source, arm, steps, dev, gold, data_receipt_sha)
            if scores != inherited["scores"][arm] or winners != selected[arm]:
                raise ValueError(f"Inherited selection differs from the current development results: {arm}")
            sources[arm] = digest(path)

    all_results, selected["combined"] = checkpoint_scores(output, "combined", STEPS, dev, gold, data_receipt_sha)
    summary = {"test_arms": list(ARMS), "checkpoints": selected, "scores": {"combined": all_results},
               "holdout": held, "dev": dev, "questions_per_seed": len(gold)}
    if current:
        summary["current_inherited_selections_sha256"] = sources
    content = json.dumps(summary, sort_keys=True, indent=2) + "\n"
    path = output / "selection.json"
    if path.exists():
        if path.read_text() != content:
            raise ValueError("Checkpoint selection is already frozen")
    else:
        with path.open("x") as stream:
            stream.write(content)
    print(json.dumps({arm: {seed: row["step"] for seed, row in seeds.items()} for arm, seeds in selected.items()}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("select", "select-current", "dev", "test"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    work = args.work.resolve()
    if not work.is_relative_to(args.root.resolve()):
        parser.error("Follow-up outputs must stay within the experiment root")
    if args.action in ("select", "select-current"):
        select(work, current=args.action == "select-current")
        return
    if not args.arm or args.seed is None or (args.action == "dev" and args.arm != "combined"):
        parser.error("Prediction requires an arm and seed; only the combined arm uses new development inference")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from predict import run_prediction
    args.split = args.action
    inherited = REFERENCES[args.arm][0] if args.arm in REFERENCES else None
    run_prediction(args, subdirectory="confirmation", independent_holdout=True, source_subdirectory=inherited)


if __name__ == "__main__":
    main()
