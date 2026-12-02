"""Regression checks for donor identity, semantic labels, adapter and resume boundaries."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from prepare_visual import pair_images
from run_visual import selected_adapter, text_messages, view


class VisualInputsTests(unittest.TestCase):
    def setUp(self):
        self.case = {"question": "Which event is depicted?", "options": ["ran", "sat", "slept", "stood"],
                     "image": "a.png", "wrong_image": "b.png", "permutation": [2, 3, 0, 1]}

    def test_only_image_changes_across_primary_conditions(self):
        views = [view(self.case, condition, "original", "Read.") for condition in ("correct", "wrong", "none")]
        self.assertEqual([item[1] for item in views], ["a.png", "b.png", None])
        self.assertEqual(len(set(item[0] for item in views)), 1)
        self.assertEqual(text_messages(views[2][0])[0]["content"], [{"type": "text", "text": views[2][0]}])

    def test_permuted_letter_maps_back_to_original_option(self):
        prompt, _, indices = view(self.case, "wrong", "permuted", "Read.")
        self.assertIn("A. slept", prompt)
        self.assertEqual("ABCD"[indices[0]], "C")

    def test_donors_are_safe_and_one_to_one(self):
        ids = ["a", "b", "c", "d", "e"]
        excluded = {frozenset(("a", "c"))}
        donors = pair_images(ids, excluded, "completion")
        self.assertEqual(Counter(donors.values()), Counter(ids))
        self.assertTrue(all(a != b and frozenset((a, b)) not in excluded for a, b in donors.items()))
        self.assertEqual(donors, pair_images(reversed(ids), excluded, "completion"))

    def test_pinned_adapter_rejects_file_from_different_run(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            names = ("adapter_config.json", "adapter_model.safetensors")
            expected = {}
            for name in names:
                (root / name).write_bytes(name.encode())
                expected[name] = hashlib.sha256(name.encode()).hexdigest()
            selection = root / "selection.json"
            selection.write_text(json.dumps({"checkpoints": {"real": {"42": {"adapter": expected, "step": 97}}}}))
            self.assertEqual(selected_adapter("real", 42, root, selection), (97, expected))
            (root / names[1]).write_bytes(b"other")
            with self.assertRaisesRegex(ValueError, "Weights do not match"):
                selected_adapter("real", 42, root, selection)


if __name__ == "__main__":
    unittest.main()
