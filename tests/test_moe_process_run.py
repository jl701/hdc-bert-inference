"""Startup authorization boundaries; CPU only, no live network or GPU work."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from benchmarks import moe_process_run as guard
from benchmarks import moe_wfp as wfp
from benchmarks import run_offline
from tests.test_moe_process_setup import APP, blocked_probe


def receipt():
    return {'time': datetime.now(timezone.utc).isoformat(), 'identity': {'pinned': True},
            'snapshot': {'program': str(wfp.PROGRAM),
                         'sublayer': dict(wfp.describe_sublayer(wfp.make_sublayer()), weight=65534),
                         'filters': {f: wfp.describe_filter(wfp.make_filter(f, APP)) for f in wfp.LAYERS}},
            'probe': blocked_probe(), 'training_started': False}


class GuardTests(unittest.TestCase):
    def test_missing_launcher_optout_cannot_start_training(self):
        with patch.dict(guard.os.environ, {'POWERSHELL_TELEMETRY_OPTOUT': ''}):
            with self.assertRaisesRegex(RuntimeError, 'Launcher PowerShell telemetry'):
                guard.verify_launcher_optout()
        with patch.dict(guard.os.environ, {'POWERSHELL_TELEMETRY_OPTOUT': '1'}):
            guard.verify_launcher_optout()

    def check_receipt(self, value, removal=False):
        with tempfile.TemporaryDirectory() as folder, patch.object(guard, 'OUT', Path(folder)), \
             patch.object(wfp, 'Engine') as engine:
            engine.return_value.app_id.return_value = APP
            base = Path(folder) / 'manual_isolation'
            base.mkdir()
            (base / '20261206T103336_process_block_ready.json').write_text(json.dumps(value))
            if removal:
                (base / '20990101T000000_process_block_removed.json').write_text('{}')
            return guard.installation_receipt({'pinned': True})

    def test_valid_receipt_accepts_actual_assigned_priority(self):
        self.assertEqual(self.check_receipt(receipt())['snapshot']['sublayer']['weight'], 65534)

    def test_stale_or_future_receipt_rejected(self):
        for hours in (-13, 1):
            value = receipt()
            value['time'] = (datetime.now(timezone.utc) + timedelta(hours=hours)).isoformat()
            with self.assertRaisesRegex(RuntimeError, 'expired|invalid time'):
                self.check_receipt(value)

    def test_recorded_removal_invalidates_previous_receipt(self):
        with self.assertRaisesRegex(RuntimeError, 'removed'):
            self.check_receipt(receipt(), removal=True)

    def test_incomplete_or_foreign_filter_not_accepted(self):
        value = receipt()
        del value['snapshot']['filters']['bind_ipv6']
        with self.assertRaisesRegex(RuntimeError, 'four'):
            self.check_receipt(value)
        value = receipt()
        value['snapshot']['filters']['ipv4']['app_id_hex'] = b'other.exe'.hex()
        with self.assertRaisesRegex(RuntimeError, 'filter mismatch'):
            self.check_receipt(value)

    def test_runtime_and_native_probe_evidence_are_required(self):
        value = receipt()
        value['identity'] = {'pinned': False}
        with self.assertRaisesRegex(RuntimeError, 'runtime'):
            self.check_receipt(value)
        value = receipt()
        value['probe']['cases'][0]['winerror'] = 10060
        with self.assertRaisesRegex(RuntimeError, 'not verifiably denied'):
            self.check_receipt(value)

    def test_phase_and_config_cannot_change_through_isolated_mode(self):
        args = ['benchmarks.train_moe', '--config', str(guard.CONFIG), '--phase', 'selected']
        self.assertEqual(guard.validate_invocation(args)['phase'], 'selected')
        for position, replacement in ((0, 'unittest'), (2, 'unapproved.json'), (4, 'pilot')):
            altered = list(args)
            altered[position] = replacement
            with self.assertRaisesRegex(RuntimeError, 'approved'):
                guard.validate_invocation(altered)
        with self.assertRaises(RuntimeError):
            guard.validate_invocation(args + ['--override'])

    def test_quality_failure_cannot_expand_benchmarks(self):
        with patch.object(guard, 'read', return_value={'moe_quality_goal_met': False}):
            with self.assertRaisesRegex(RuntimeError, 'quality gate'):
                guard.validate_invocation(['benchmarks.measure_moe', '--config', str(guard.CONFIG), '--phase', 'screen'])

    def test_diagnostics_retains_the_same_quality_gate(self):
        args = ['benchmarks.measure_moe', '--config', str(guard.CONFIG), '--phase', 'diagnostics']
        with patch.object(guard, 'read', return_value={'moe_quality_goal_met': False}):
            with self.assertRaisesRegex(RuntimeError, 'quality gate'):
                guard.validate_invocation(args)
        with patch.object(guard, 'read', return_value={'moe_quality_goal_met': True}):
            self.assertEqual(guard.validate_invocation(args)['phase'], 'diagnostics')

    def test_administrator_or_shared_python_cannot_run_training(self):
        with patch.object(guard, 'is_admin', return_value=True), patch.object(guard, 'preflight') as preflight:
            with self.assertRaisesRegex(RuntimeError, 'ordinary user'):
                guard.verify_process_isolation()
            preflight.assert_not_called()
        with patch.object(guard, 'is_admin', return_value=False), \
             patch.object(guard, 'native_image', return_value=Path('C:/different/python.exe')), \
             patch.object(guard, 'preflight') as preflight:
            with self.assertRaisesRegex(RuntimeError, 'dedicated'):
                guard.verify_process_isolation()
            preflight.assert_not_called()

    def test_failed_os_proof_prevents_ml_entry_and_audit_false_positive(self):
        args = ['run_offline', '--process-isolated', 'benchmarks.train_moe',
                '--config', str(guard.CONFIG), '--phase', 'selected']
        with patch('sys.argv', args), patch.object(guard, 'verify_process_isolation', side_effect=RuntimeError('native proof failed')), \
             patch.object(run_offline, 'configure') as configure, patch.object(run_offline.runpy, 'run_module') as launch:
            with self.assertRaisesRegex(RuntimeError, 'native proof failed'):
                run_offline.main()
            configure.assert_not_called()
            launch.assert_not_called()

    def test_historic_pause_still_blocks_unprotected_entry(self):
        args = ['run_offline', 'benchmarks.train_moe', '--config', str(guard.CONFIG), '--phase', 'selected']
        with patch('sys.argv', args), patch.object(run_offline, 'configure'), \
             patch.object(run_offline.Path, 'exists', return_value=True), patch.object(run_offline.runpy, 'run_module') as launch:
            with self.assertRaisesRegex(SystemExit, 'paused by host review'):
                run_offline.main()
            launch.assert_not_called()


if __name__ == '__main__':
    unittest.main()
