"""Score the matched native-data experiment and export its compact CPU replay bundle."""
import argparse
import gzip
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from predict import ARMS, SEEDS, STEPS
from score import digest, read_json, rows_by_id, score

sys.path.insert(0, str(Path(__file__).resolve().parent / "ablations"))
from export import choices


def publish(path, payload):
    """Atomically create a file or verify a previously completed export."""
    with TemporaryDirectory(dir=path.parent) as directory:
        pending = Path(directory) / "export"
        pending.write_bytes(payload)
        try:
            os.link(pending, path)
        except FileExistsError:
            if path.read_bytes() != payload:
                raise ValueError(f"Existing export differs: {path}")


def bound_choices(directory, ids, arm, seed, step, split, training_hash, checkpoint, selection_hash, dataset):
    value = choices(directory, ids)
    expected = {
        "arm": arm, "seed": seed, "step": step, "split": split,
        "training_receipt_sha256": training_hash, "selection_sha256": selection_hash, **dataset,
        "adapter": {"adapter_config.json": checkpoint["adapter_config_sha256"],
                    "adapter_model.safetensors": checkpoint["adapter_sha256"]},
    }
    if any(value["binding"].get(key) != required for key, required in expected.items()):
        raise ValueError(f"Prediction metadata differs from the training/selection receipt: {directory}")
    labels = value["choices"]
    if (len(labels) != len(ids) or set(labels) - set("ABCD-") or
            value["completion"]["cases"] != len(ids) or value["completion"]["valid"] != len(ids) - labels.count("-")):
        raise ValueError(f"Unexpected parsed choices: {directory}")
    return value


def export(root, work, jobs):
    frozen = root / "final-expansion"
    selection_path = work / "selection.json"
    selection = read_json(selection_path)
    scores = score(work / "test-runs", frozen, selection_path)
    selection_hash = scores["selection"]["sha256"]
    dev_rows, dev_hash = rows_by_id(work / "prepared/native-dev/inputs.jsonl")
    test_rows, _ = rows_by_id(frozen / "native/inputs.jsonl")
    dev_ids = list(dev_rows)
    test_ids = [key for key, row in test_rows.items() if not row["pilot_group"]]
    if dev_hash != selection["dev"]["inputs_sha256"] or len(dev_ids) != selection["questions_per_seed"]:
        raise ValueError("Development roster differs from checkpoint selection")
    hashes = scores["cohort"]["sha256"]
    test_dataset = {"inputs_sha256": hashes["inputs.jsonl"], "manifest_sha256": hashes["manifest.json"],
                    "reference_protocol_sha256": hashes["protocol.json"]}
    dev_dataset = {**test_dataset, "inputs_sha256": dev_hash, "manifest_sha256": selection["dev"]["manifest_sha256"]}
    training, dev, test = {}, {}, {}
    for arm in ARMS:
        for seed in SEEDS:
            name = f"{arm}-{seed}"
            receipt_path = work / "runs" / name / "run-receipt.json"
            receipt = training[name] = read_json(receipt_path)
            if (receipt["arm"], receipt["seed"]) != (arm, seed):
                raise ValueError(f"Mislabelled training receipt: {receipt_path}")
            training_hash = digest(receipt_path)
            selected_rows = {row["step"]: row for row in selection["scores"][arm][str(seed)]}
            for step in STEPS:
                checkpoint = receipt["checkpoints"][str(step)]
                value = bound_choices(work / "dev-runs" / name / str(step), dev_ids, arm, seed, step,
                                      "dev", training_hash, checkpoint, None, dev_dataset)
                if any(value["completion"][field] != selected_rows[step][field]
                       for field in ("ledger_sha256", "binding_sha256")):
                    raise ValueError(f"Development output differs from selection: {name}/{step}")
                dev[f"{name}/{step}"] = value
            if arm in ("baseline", scores["selection"]["profile"]):
                step = selection["checkpoints"][arm][str(seed)]["step"]
                value = bound_choices(work / "test-runs" / name, test_ids, arm, seed, step, "test",
                                      training_hash, receipt["checkpoints"][str(step)], selection_hash, test_dataset)
                if value["completion"]["ledger_sha256"] != scores["per_run"][name]["ledger_sha256"]:
                    raise ValueError(f"Scored test ledger changed: {name}")
                test[name] = value

    report = {"job_ids": jobs, "dev_ids": dev_ids, "test_ids": test_ids, "selection": selection,
              "scores": scores, "training": training, "dev": dev, "test": test}
    results = work / "results"
    results.mkdir(exist_ok=True)
    bundle = results / "compact-results.json.gz"
    encoded = gzip.compress(json.dumps(report, sort_keys=True, separators=(",", ":")).encode(), mtime=0)
    previous_bundle = bundle.exists()
    if previous_bundle:
        existing = json.loads(gzip.decompress(bundle.read_bytes()))
        # A retry can finish in a new allocation even when all predictions are identical.
        existing.pop("job_ids")
        if existing != {key: value for key, value in report.items() if key != "job_ids"}:
            raise ValueError(f"Existing compact bundle differs: {bundle}")
    score_bytes = (json.dumps(scores, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    publish(work / "scores.json", score_bytes)
    publish(results / "scores.json", score_bytes)
    publish(results / "selection.json", selection_path.read_bytes())
    if not previous_bundle:
        publish(bundle, encoded)
    print(f"Exported {len(training)} training receipts, {len(dev)} dev and {len(test)} test ledgers to {bundle}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Experiment directory containing final-expansion")
    parser.add_argument("--work", type=Path, required=True, help="Private matched-data run directory")
    parser.add_argument("--job", required=True, action="append", help="Slurm job ID, repeat for multiple allocations")
    args = parser.parse_args()
    export(args.root.resolve(), args.work.resolve(), args.job)
