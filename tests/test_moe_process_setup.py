"""Scoped WFP safety checks. No real filters, ML or network calls are made."""
import ctypes
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

from benchmarks import moe_process_setup as setup
from benchmarks import moe_wfp as wfp

APP = ('\\device\\harddiskvolume1\\project\\process_runtime\\python.exe\0').encode('utf-16-le')


def blocked_probe():
    return {'native_image': str(wfp.PROGRAM), 'probe_kind': 'native_bind_v2', 'cases': [
        {'family': family, 'protocol': protocol, 'address': address, 'operation': 'bind',
         'blocked': True, 'winerror': 10013}
        for family, addresses in (('ipv4', ('127.0.0.1', '0.0.0.0')), ('ipv6', ('::1', '::')))
        for protocol in ('tcp', 'udp') for address in addresses
    ]}


class WfpScopeTests(unittest.TestCase):
    def test_native_64_bit_structure_layouts(self):
        self.assertEqual([ctypes.sizeof(t) for t in (wfp.GUID, wfp.Blob, wfp.Value, wfp.Condition, wfp.Filter, wfp.Sublayer)],
                         [16, 16, 16, 40, 200, 72])
        self.assertEqual(wfp.Filter.conditions.offset, 120)
        self.assertEqual(wfp.Filter.action.offset, 128)
        self.assertEqual(wfp.Filter.id.offset, 176)

    def test_each_family_blocks_only_the_exact_application(self):
        for family in wfp.LAYERS:
            rule = wfp.make_filter(family, APP)
            self.assertEqual(rule.condition_count, 1)
            snapshot = wfp.describe_filter(rule)
            wfp.validate_filter(snapshot, family, APP)
            self.assertEqual(snapshot['app_id_hex'], APP.hex())

    def test_bfe_assigned_weight_is_metadata_not_ownership(self):
        snapshot = wfp.describe_sublayer(wfp.make_sublayer())
        for assigned in (0, 65533, 65534, 65535):
            actual = dict(snapshot, weight=assigned)
            self.assertEqual(wfp.validate_sublayer(actual)['weight'], assigned)
        for invalid in (-1, 65536, None, '65534'):
            with self.assertRaisesRegex(RuntimeError, 'weight'):
                wfp.validate_sublayer(dict(snapshot, weight=invalid))

    def test_sublayer_identity_and_persistence_checks_remain_strict(self):
        snapshot = wfp.describe_sublayer(wfp.make_sublayer())
        for key, value in [('key', wfp.FILTER_KEYS['ipv4']), ('name', 'unrelated'),
                           ('description', 'other.exe'), ('flags', 0), ('provider_present', True)]:
            with self.assertRaisesRegex(RuntimeError, '"' + key + '"'):
                wfp.validate_sublayer(dict(snapshot, weight=65534, **{key: value}))

    def test_install_preserves_owned_connect_rules_and_adds_bind_rules_only(self):
        engine = object.__new__(wfp.Engine)
        engine.handle = ctypes.c_void_p(123)
        engine.dll = Mock()
        for name in ('FwpmTransactionBegin0', 'FwpmFilterAdd0', 'FwpmTransactionCommit0'):
            getattr(engine.dll, name).return_value = 0
        engine.app_id = Mock(return_value=APP)
        engine.get_sublayer = Mock(return_value=dict(wfp.describe_sublayer(wfp.make_sublayer()), weight=65534))
        engine.get_filter = Mock(side_effect=lambda family:
            wfp.describe_filter(wfp.make_filter(family, APP)) if family in ('ipv4', 'ipv6') else None)
        engine.inspect = Mock(return_value={'validated': True})
        with patch.object(wfp.C.windll.shell32, 'IsUserAnAdmin', return_value=1):
            self.assertEqual(engine.change('install'), {'validated': True})
        added = {call.args[1]._obj.key.text() for call in engine.dll.FwpmFilterAdd0.call_args_list}
        self.assertEqual(added, {wfp.FILTER_KEYS['bind_ipv4'], wfp.FILTER_KEYS['bind_ipv6']})
        engine.dll.FwpmSubLayerAdd0.assert_not_called()
        engine.dll.FwpmFilterDeleteByKey0.assert_not_called()
        engine.dll.FwpmTransactionCommit0.assert_called_once()

    def test_no_unconditional_or_empty_application_filter(self):
        with self.assertRaises(ValueError):
            wfp.make_filter('ipv4', b'')
        rule = wfp.make_filter('ipv4', APP)
        rule.condition_count = 0
        with self.assertRaisesRegex(RuntimeError, 'exactly one'):
            wfp.describe_filter(rule)

    def test_unowned_or_differently_scoped_filter_rejected(self):
        snapshot = wfp.describe_filter(wfp.make_filter('ipv4', APP))
        for key, value in [('app_id_hex', b'other.exe'.hex()), ('key', wfp.FILTER_KEYS['ipv6']),
                           ('condition_field', wfp.LAYERS['ipv4']), ('condition_match', 1),
                           ('action', 0x1002), ('provider_present', True)]:
            changed = dict(snapshot, **{key: value})
            with self.assertRaises(RuntimeError):
                wfp.validate_filter(changed, 'ipv4', APP)

    def test_disabled_or_nonpersistent_filter_rejected(self):
        snapshot = wfp.describe_filter(wfp.make_filter('ipv4', APP))
        for flags in (0, 1, 8, 0x29, 0x19):
            with self.assertRaises(RuntimeError):
                wfp.validate_filter(dict(snapshot, flags=flags), 'ipv4', APP)

    def test_second_filter_failure_aborts_atomic_transaction(self):
        engine = object.__new__(wfp.Engine)
        engine.handle = ctypes.c_void_p(123)
        engine.dll = Mock()
        engine.dll.FwpmTransactionBegin0.return_value = 0
        engine.dll.FwpmFilterAdd0.side_effect = [0, 5]
        engine.app_id = Mock(return_value=APP)
        engine.get_sublayer = Mock(return_value={'already_owned': True})
        engine.get_filter = Mock(return_value=None)
        engine.inspect = Mock()
        with patch.object(wfp.C.windll.shell32, 'IsUserAnAdmin', return_value=1):
            with self.assertRaises(wfp.WfpError):
                engine.change('install')
        engine.dll.FwpmTransactionAbort0.assert_called_once()
        engine.dll.FwpmTransactionCommit0.assert_not_called()
        engine.inspect.assert_not_called()


class TransitionTests(unittest.TestCase):
    def test_all_eight_actual_bind_access_denials_required(self):
        setup.assert_probe_blocked(blocked_probe())
        bad = blocked_probe()
        bad['cases'].pop()
        with self.assertRaises(RuntimeError):
            setup.assert_probe_blocked(bad)
        for error in (None, 10060, 10061):
            bad = blocked_probe()
            bad['cases'][0]['winerror'] = error
            with self.assertRaises(RuntimeError):
                setup.assert_probe_blocked(bad)

    def test_legacy_or_non_bind_observations_cannot_authorize_cleanup(self):
        for mutate in (lambda p: p.pop('probe_kind'),
                       lambda p: p['cases'][0].update(operation='sendto')):
            bad = blocked_probe()
            mutate(bad)
            with self.assertRaisesRegex(RuntimeError, 'eight'):
                setup.assert_probe_blocked(bad)

    def test_probe_of_shared_python_is_not_accepted(self):
        bad = blocked_probe()
        bad['native_image'] = str(setup.BASE_PYTHON)
        with self.assertRaisesRegex(RuntimeError, 'executable mismatch'):
            setup.assert_probe_blocked(bad)

    def test_nonadmin_setup_cannot_mutate_filters(self):
        with patch.object(setup, 'is_admin', return_value=False), patch.object(wfp, 'Engine') as engine:
            with self.assertRaisesRegex(RuntimeError, 'administrator'):
                setup.install()
            engine.assert_not_called()

    def test_shared_rules_preserved_when_new_native_probe_fails(self):
        bad = blocked_probe()
        bad['cases'][0].update(blocked=False, winerror=None)
        with tempfile.TemporaryDirectory() as folder, patch.object(setup, 'OUT', Path(folder)), \
             patch.object(setup, 'is_admin', return_value=True), patch.object(setup, 'verify_runtime'), \
             patch.object(wfp, 'Engine') as engine, patch.object(setup, 'run_probe_child', return_value=bad), \
             patch.object(setup, 'firewall') as cleanup, patch.object(setup, 'record') as record:
            engine.return_value.__enter__.return_value.change.return_value = {'owned': True}
            with self.assertRaisesRegex(RuntimeError, 'not verifiably denied'):
                setup.install()
            cleanup.assert_not_called()
            record.assert_not_called()

    def test_cleanup_is_limited_to_existing_owned_rule_remover_after_proof(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(setup, 'OUT', Path(folder)), \
             patch.object(setup, 'is_admin', return_value=True), patch.object(setup, 'verify_runtime'), \
             patch.object(wfp, 'Engine') as engine, patch.object(setup, 'run_probe_child', return_value=blocked_probe()), \
             patch.object(setup, 'firewall', return_value={'removed_group': 'HDC-MoE-20261205-Offline'}) as cleanup, \
             patch.object(setup, 'read', return_value={'pinned': True}), \
             patch.object(setup, 'record', return_value='local-receipt.json'):
            engine.return_value.__enter__.return_value.change.return_value = {'owned': True}
            result = setup.install()
            cleanup.assert_called_once_with('remove')
            self.assertTrue(result['native_probe_passed'])
            self.assertFalse(result['training_started'])

    def test_failed_setup_saves_diagnostic_without_training(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(setup, 'OUT', Path(folder)), \
             patch('benchmarks.local_moe.OUT', Path(folder)), \
             patch.object(setup, 'install', side_effect=RuntimeError('mismatch: weight evidence')), \
             patch('sys.argv', ['moe_network_setup.py', 'install']), patch('sys.stderr'):
            with self.assertRaises(SystemExit) as failure:
                setup.main()
            self.assertEqual(failure.exception.code, 1)
            files = list((Path(folder) / 'manual_isolation').glob('*_process_setup_error.json'))
            self.assertEqual(len(files), 1)
            detail = json.loads(files[0].read_text())
            self.assertEqual(detail['message'], 'mismatch: weight evidence')
            self.assertFalse(detail['training_started'])

    def test_absolute_entry_resolves_module_from_system32_without_admin_action(self):
        result = subprocess.run([str(setup.PYTHON), '-X', 'utf8',
            str(setup.ROOT / 'moe_network_setup.py'), '--help'], cwd='C:/Windows/System32',
            capture_output=True, text=True, encoding='utf-8', timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('install', result.stdout)


if __name__ == '__main__':
    unittest.main()
