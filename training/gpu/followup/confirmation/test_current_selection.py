"""Independent training jobs may have different timing bytes in their ledgers."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import confirm_eval as select


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")
    return select.digest(path)


def table(path, items, field):
    groups = 77 if items == 433 else 96
    path.mkdir(parents=True)
    ids = [f"{field}-{i}" for i in range(items)]
    for name, records in (
        ("inputs", [{"id": k, "group_id": i % groups} for i, k in enumerate(ids)]),
        ("gold", [{"id": k, "answer": "A"} for k in ids]),
    ):
        (path / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    hashes = {f"{key}_sha256": select.digest(path / f"{key}.jsonl") for key in ("inputs", "gold")}
    manifest = dict(hashes, n_questions=items, n_images=groups)
    write(path / "manifest.json", manifest)
    return hashes, ids


class CurrentSelectionTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.held = self.work / "confirmation/prepared"
        self.dev = self.work / "prepared/native-dev"
        held, _ = table(self.held, 433, "holdout")
        dev, ids = table(self.dev, 96, "dev")
        tables = patch.object(select, "EVALUATION_TABLES", {"holdout": held, "dev": dev})
        tables.start()
        self.addCleanup(tables.stop)
        seeds = patch.object(select, "SEEDS", (42,))
        seeds.start()
        self.addCleanup(seeds.stop)
        holdout = patch.object(select, "HOLDOUT_MANIFEST", select.digest(self.held / "manifest.json"))
        holdout.start()
        self.addCleanup(holdout.stop)
        self.dev_binding = dict(dev, manifest_sha256=select.digest(self.dev / "manifest.json"))
        data_sha = write(self.work / "prepared/selection-receipt.json", {
            "real_mix_dataset_sha256": select.REAL_DATASET, "native_dev_manifest_sha256": self.dev_binding["manifest_sha256"]})
        refs = {}
        for arm, source, steps in (("real", "", (25, 50, 75, 97)), ("batch4", "ablations", select.STEPS),
                                   ("combined", "confirmation", select.STEPS)):
            root = self.work / source
            adapter = {"adapter_model.safetensors": "weights", "adapter_config.json": "config"}
            receipt = {"checkpoint_steps": steps, "arm": arm, "seed": 42, "data_selection_sha256": data_sha,
                       "dataset_sha256": select.REAL_DATASET,
                       "checkpoints": {str(s): {"adapter_sha256": "weights", "adapter_config_sha256": "config"} for s in steps}}
            receipt_sha = write(root / f"runs/{arm}-42/run-receipt.json", receipt)
            entries = []
            for step in steps:
                out = root / f"dev-runs/{arm}-42/{step}"
                binding = {"arm": arm, "seed": 42, "step": step, "split": "dev", "adapter": adapter,
                           "training_receipt_sha256": receipt_sha, **self.dev_binding}
                bind_sha = write(out / "binding.json", binding)
                ledger = out / "responses.jsonl"
                ledger.write_text("".join(json.dumps({"id": i, "choice": "A", "latency_s": 2.0}) + "\n" for i in ids))
                completed = {"binding_sha256": bind_sha, "ledger_sha256": select.digest(ledger)}
                write(out / "completion.json", completed)
                entries.append(dict(completed, correct=len(ids), adapter=adapter, step=step))
            if arm != "combined":
                path = root / "selection.json"
                hash_ = write(path, {"dev": self.dev_binding, "scores": {arm: {"42": entries}},
                                     "checkpoints": {arm: {"42": entries[0]}}})
                refs[arm] = source, hash_
        references = patch.object(select, "REFERENCES", refs)
        references.start()
        self.addCleanup(references.stop)

    def run_selection(self, current=False):
        with redirect_stdout(io.StringIO()):
            select.select(self.work, current=current)
        return select.read(self.work / "confirmation/selection.json")

    def test_archive_remains_locked_current_records_its_own_receipts(self):
        archived = self.run_selection()
        self.assertNotIn("current_inherited_selections_sha256", archived)
        (self.work / "confirmation/selection.json").unlink()
        run = self.work / "dev-runs/real-42/25"
        ledger = run / "responses.jsonl"
        ledger.write_text(ledger.read_text().replace("2.0", "2.1"))
        new_hash = select.digest(ledger)
        completion = select.read(run / "completion.json")
        write(run / "completion.json", dict(completion, ledger_sha256=new_hash))
        prior = select.read(self.work / "selection.json")
        prior["scores"]["real"]["42"][0]["ledger_sha256"] = new_hash
        prior["checkpoints"]["real"]["42"]["ledger_sha256"] = new_hash
        prior_sha = write(self.work / "selection.json", prior)
        with self.assertRaisesRegex(ValueError, "Inherited checkpoint selection changed"):
            self.run_selection()
        manifest = self.held / "manifest.json"
        write(manifest, dict(select.read(manifest), preparation_script="new"))
        with self.assertRaisesRegex(ValueError, "manifest differs"):
            self.run_selection()
        current = self.run_selection(current=True)
        self.assertEqual(current["current_inherited_selections_sha256"]["real"], prior_sha)
        self.assertEqual(current["checkpoints"]["real"]["42"]["step"], 25)
        self.assertEqual(current, self.run_selection(current=True))

    def test_changed_answers_are_rejected_even_with_updated_manifest(self):
        path = self.held / "gold.jsonl"
        path.write_text(path.read_text().replace('"answer": "A"', '"answer": "B"', 1))
        manifest = self.held / "manifest.json"
        write(manifest, dict(select.read(manifest), gold_sha256=select.digest(path)))
        with self.assertRaisesRegex(ValueError, "Original holdout input or gold bytes changed"):
            self.run_selection(current=True)

    def test_inherited_selection_must_match_scores(self):
        path = self.work / "selection.json"
        prior = select.read(path)
        prior["checkpoints"]["real"]["42"] = prior["scores"]["real"]["42"][-1]
        write(path, prior)
        with self.assertRaisesRegex(ValueError, "current development results"):
            self.run_selection(current=True)


if __name__ == "__main__":
    unittest.main()
