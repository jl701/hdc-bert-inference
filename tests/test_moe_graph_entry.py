"""The optional graph benchmark must preserve the GPU execution boundary."""
import unittest
from unittest.mock import patch

from benchmarks import moe_process_run as guard
from benchmarks import run_offline


class GraphEntryTests(unittest.TestCase):
    def test_graph_benchmark_requires_the_same_formal_quality_gate(self):
        args = ["benchmarks.measure_moe_graphs", "--config", str(guard.CONFIG), "--phase", "compare"]
        with patch.object(guard, "read", return_value={"moe_quality_goal_met": False}):
            with self.assertRaisesRegex(RuntimeError, "quality gate"):
                guard.validate_invocation(args)
        with patch.object(guard, "read", return_value={"moe_quality_goal_met": True}):
            self.assertEqual(guard.validate_invocation(args)["phase"], "compare")
        with self.assertRaisesRegex(RuntimeError, "approved"):
            guard.validate_invocation(args + ["--skip-isolation"])

    def test_graph_entry_cannot_bypass_the_historic_pause(self):
        args = ["run_offline", "benchmarks.measure_moe_graphs", "--config", str(guard.CONFIG), "--phase", "compare"]
        with patch("sys.argv", args), patch.object(run_offline, "configure"), \
             patch.object(run_offline.Path, "exists", return_value=True), \
             patch.object(run_offline.runpy, "run_module") as launch:
            with self.assertRaisesRegex(SystemExit, "paused by host review"):
                run_offline.main()
            launch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
