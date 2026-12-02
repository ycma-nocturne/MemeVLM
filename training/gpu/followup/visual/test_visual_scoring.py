"""Regression checks for pairing, grouped inference and option-order accounting."""
import json
from pathlib import Path
import tempfile
import unittest

from score_visual import Run, digest, load_run, native_cohort, summarize


def write(path, value):
    path.write_text(json.dumps(value))


def save_lines(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


class VisualScoringTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cases = {}
        for idx in range(4):
            group = "first" if idx < 3 else "second"
            key = f"q{idx}"
            self.cases[key] = {"id": key, "group_id": group, "question_type": group,
                               "image": group + ".png", "image_sha256": group, "wrong_image": "other.png",
                               "question": "Choose.", "options": ["v", "w", "x", "y"], "permutation": [2, 3, 0, 1]}
        self.labels = {key: "A" for key in self.cases}

    def fixture_runs(self):
        runs = {}
        for arm in ("baseline", "real"):
            for view in ("correct", "wrong"):
                labels = list("ABBA")
                if arm == "real" and view == "correct":
                    labels = list("AAAA")
                if arm == "real" and view == "wrong":
                    labels = ["A", None, "B", "A"]
                runs[(arm + "-42", view, "original")] = Run(dict(zip(self.labels, labels)), arm, 25, {}, "P", {}, "")
        return runs

    def test_interaction_groups_and_macro(self):
        results = summarize(self.cases, self.labels, self.fixture_runs(), [42], ["correct", "wrong"], ["original"], 200)
        order = results["orders"]["original"]
        self.assertEqual(results["images"], 2)
        self.assertEqual(order["conditions"]["wrong"]["per_run"]["real-42"]["valid"], 3)
        self.assertEqual(order["conditions"]["wrong"]["by_arm"]["real"]["accuracy"], .5)
        self.assertAlmostEqual(order["conditions"]["wrong"]["by_arm"]["real"]["type_macro_accuracy"], 2 / 3)
        effect = order["contrasts"]["gain_correct_minus_wrong"]
        self.assertEqual(effect["per_seed_delta"], {"42": .5})
        # One sampled image repeated twice gives 0 or 2/3; pooling the two gives 1/2.
        self.assertEqual(effect["ci95"], [0.0, 2 / 3])

    def test_incompatible_weights_or_partial_pairs(self):
        runs = self.fixture_runs()
        run = runs[("real-42", "wrong", "original")]
        run.step = 50
        with self.assertRaisesRegex(ValueError, "different model checkpoints"):
            summarize(self.cases, self.labels, runs, [42], ["correct", "wrong"], ["original"])
        run.step = 25
        del run.choices["q0"]
        with self.assertRaisesRegex(ValueError, "incomplete cohort"):
            summarize(self.cases, self.labels, runs, [42], ["correct", "wrong"], ["original"])

    def test_source_pilot_and_manifest_alignment(self):
        extra = {**self.cases["q1"], "id": "pilot", "pilot_group": True}
        save_lines(self.root / "inputs.jsonl", list(self.cases.values()) + [extra])
        save_lines(self.root / "gold.jsonl", [{"id": k, "answer": "A"} for k in (*self.labels, "pilot")])
        write(self.root / "manifest.json", {"gold_sha256": digest(self.root / "gold.jsonl")})
        manifest = {"cases": list(self.cases.values()), "source_inputs_sha256": digest(self.root / "inputs.jsonl"),
                    "source_manifest_sha256": digest(self.root / "manifest.json")}
        cases, labels = native_cohort(self.root, manifest)
        self.assertEqual(labels, self.labels)
        self.assertEqual(cases.keys(), self.cases.keys())
        manifest["cases"] = manifest["cases"][:2]
        with self.assertRaisesRegex(ValueError, "exactly"):
            native_cohort(self.root, manifest)
        save_lines(self.root / "gold.jsonl", [{"id": k, "answer": "B"} for k in (*self.labels, "pilot")])
        with self.assertRaisesRegex(ValueError, "gold differs"):
            native_cohort(self.root, manifest)

    def test_permuted_ledger_semantic_remap(self):
        binding = dict(split="dev", arm="real", seed=42, condition="none", order="permuted", manifest_sha256="m",
                       model_files={}, policy={}, prompt="P", adapter={}, step=25)
        write(self.root / "binding.json", binding)
        rows = [dict(id=c["id"], choice="C", semantic_choice="A", source_image=c["image"], input_image=None,
                     group_id=c["group_id"], question_type=c["question_type"], condition="none", order="permuted")
                for c in self.cases.values()]
        def set_ledger():
            save_lines(self.root / "responses.jsonl", rows)
            write(self.root / "completion.json", {"cases": len(rows), "ledger_sha256": digest(self.root / "responses.jsonl"),
                                                  "binding_sha256": digest(self.root / "binding.json")})

        args = self.root, self.cases, "m", "dev", "real", 42, "none", "permuted"
        set_ledger()
        self.assertEqual(load_run(*args).choices, self.labels)
        rows[-1]["semantic_choice"] = "C"
        set_ledger()
        with self.assertRaisesRegex(ValueError, "semantic letter"):
            load_run(*args)
        rows.pop()
        set_ledger()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            load_run(*args)


if __name__ == "__main__":
    unittest.main()
