import tempfile
from pathlib import Path
import unittest
import torch
from benchmarks.moe_protocol import selection_split,stratified,classification_metrics,GpuBudget,read_json
from benchmarks.train_moe import training_loss
from benchmarks.moe_conversion import balanced_partition


class ProtocolTests(unittest.TestCase):
    def test_test_split_forbidden(self):
        with self.assertRaises(ValueError):selection_split({"test":{}},"test")

    def test_stratified_subset_reproducible_and_disjoint_indices(self):
        labels=torch.tensor([0]*100+[1]*100+[2]*100+[3]*100)
        ids=stratified(labels,64,42)
        self.assertEqual(ids,stratified(labels,64,42));self.assertEqual(len(set(ids)),64)
        self.assertEqual(torch.bincount(labels[ids]).tolist(),[16]*4)

    def test_balanced_partition_covers_once(self):
        torch.manual_seed(1)
        p=balanced_partition(torch.randn(32,8),4,42,3)
        self.assertEqual(list(p.shape),[4,8]);self.assertEqual(sorted(p.flatten().tolist()),list(range(32)))

    def test_budget_lock_and_failure_charged(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError,"deliberate"):
                with GpuBudget(Path(tmp),60,"test"):
                    with self.assertRaisesRegex(RuntimeError,"marker"):
                        with GpuBudget(Path(tmp),60,"other"):pass
                    raise RuntimeError("deliberate")
            self.assertFalse((Path(tmp)/"gpu_job_active.json").exists())
            self.assertGreater(read_json(Path(tmp)/"gpu_budget.json")["charged_seconds"],0)

    def test_metrics_and_distillation_direction(self):
        teacher=torch.tensor([[8.,0.,0.,0.],[0.,8.,0.,0.]])
        labels=torch.tensor([0,1]);cfg={"temperature":2.,"distillation_weight":1.,"balance_weight":.01}
        _,_,kd=training_loss(teacher,labels,teacher,torch.tensor(0.),cfg)
        self.assertLess(abs(float(kd)),1e-6)
        metrics=classification_metrics(teacher,labels)
        self.assertEqual(metrics["accuracy"],1.)


if __name__=="__main__":unittest.main()
