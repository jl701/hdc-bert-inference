"""Sanity checks for new paired statistical evidence; CPU tensors only."""
from pathlib import Path
import tempfile
import unittest

import torch

from benchmarks.profile_moe import paired_accuracy_evidence


class PairedEvidenceTests(unittest.TestCase):
    def test_identical_and_disjoint_predictions_have_known_intervals(self):
        labels = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
        correct = torch.nn.functional.one_hot(labels, 2).float()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for variant, logits in (("A", correct), ("N1", correct), ("D1", 1 - correct)):
                path = root / "selected" / variant
                path.mkdir(parents=True)
                torch.save(logits, path / "best_validation_logits.pt")
            evidence = paired_accuracy_evidence(root, {"labels": labels}, 42)
        vs_dense, vs_narrow = evidence["rows"]
        self.assertEqual(vs_dense["paired_stratified_bootstrap_95pct_pp"], [100.0, 100.0])
        self.assertEqual(vs_dense["moe_only_correct"], 8)
        self.assertEqual(vs_dense["baseline_only_correct"], 0)
        self.assertEqual(vs_narrow["paired_stratified_bootstrap_95pct_pp"], [0.0, 0.0])
        self.assertEqual(vs_narrow["accuracy_difference_pp"], 0.0)


if __name__ == "__main__":
    unittest.main()
