"""Verify process-only isolation before importing any ML code.

The historic pause marker is retained. This adds evidence of materially stronger
OS blocking; it never changes the managed proxy, sandbox or approval mechanism.
"""
import json
from datetime import datetime, timezone
from pathlib import Path
import os
import sys

from benchmarks import moe_wfp as wfp
from benchmarks.local_moe import OUT, ROOT, is_admin, preflight, read, record
from benchmarks.moe_process_setup import (assert_probe_blocked, native_image,
                                          probe_local_connections, verify_runtime)

CONFIG = ROOT / 'configs/moe_agnews_20261205.json'
PHASES = {'benchmarks.train_moe': {'selected'},
          'benchmarks.measure_moe': {'screen', 'confirmation', 'sensitivity', 'diagnostics'},
          'benchmarks.measure_moe_graphs': {'compare', 'bulk'}}


def validate_invocation(arguments):
    if (len(arguments) != 5 or arguments[0] not in PHASES
            or arguments[1] != '--config' or arguments[3] != '--phase'
            or arguments[4] not in PHASES[arguments[0]]
            or Path(arguments[2]).resolve() != CONFIG.resolve()):
        raise RuntimeError('Only the unchanged approved formal-training/benchmark invocation is allowed')
    if arguments[0] in {'benchmarks.measure_moe', 'benchmarks.measure_moe_graphs'}:
        selected = read(OUT / 'selected_summary.json')
        if not selected['moe_quality_goal_met']:
            raise RuntimeError('Formal MoE quality gate failed; benchmark expansion remains paused')
    return {'module': arguments[0], 'phase': arguments[4], 'config': str(CONFIG)}


def installation_receipt(identity):
    folder = OUT / 'manual_isolation'
    receipts = sorted(folder.glob('*_process_block_ready.json'))
    if not receipts:
        raise RuntimeError('No verified administrator process-isolation receipt')
    path = receipts[-1]
    removed = sorted(folder.glob('*_process_block_removed.json'))
    if removed and removed[-1].name.split('_', 1)[0] >= path.name.split('_', 1)[0]:
        raise RuntimeError('Process-isolation filters were removed after the installation receipt')
    receipt = read(path)
    age = (datetime.now(timezone.utc) - datetime.fromisoformat(receipt['time'])).total_seconds()
    if not 0 <= age <= 12 * 3600:
        raise RuntimeError('Administrator isolation receipt expired or has an invalid time')
    if receipt.get('identity') != identity or receipt.get('training_started') is not False:
        raise RuntimeError('Isolation receipt does not describe this unchanged runtime')
    snapshot = receipt['snapshot']
    if Path(snapshot['program']).resolve() != wfp.PROGRAM.resolve():
        raise RuntimeError('Isolation receipt protects a different native executable')
    wfp.validate_sublayer(snapshot['sublayer'])
    if set(snapshot['filters']) != set(wfp.LAYERS):
        raise RuntimeError('All four connect/resource-assignment filters are required')
    # This local file-identity API does not open the privileged WFP engine.
    app_id = wfp.Engine().app_id()
    for family in wfp.LAYERS:
        wfp.validate_filter(snapshot['filters'][family], family, app_id)
    assert_probe_blocked(receipt['probe'])
    return {'path': str(path), 'time': receipt['time'], 'snapshot': snapshot}


def verify_process_isolation():
    if is_admin():
        raise RuntimeError('Training must run as an ordinary user, never an administrator')
    if (native_image() != wfp.PROGRAM.resolve()
            or Path(sys.executable).resolve() != wfp.PROGRAM.resolve()
            or not sys.flags.no_site):
        raise RuntimeError('Only the dedicated native Python with site startup disabled may run ML')
    verify_launcher_optout()
    identity = verify_runtime()
    receipt = installation_receipt(identity)
    assets = preflight()
    # Must precede the Python audit hook. These eight 10013 errors must be native.
    native = probe_local_connections()
    assert_probe_blocked(native)
    proof = {'time': datetime.now(timezone.utc).isoformat(), 'pid': os.getpid(),
             'mode': 'verified_native_process_block', 'native_image': str(native_image()),
             'administrator_receipt': receipt, 'live_probe': native, 'preflight': assets,
             'original_pause_marker_preserved': (OUT / 'execution_blocked.json').exists(),
             'managed_proxy_and_approval_unchanged': True,
             'scope': 'fixed Python image; no external connection allowed; original host approval remains active'}
    proof['receipt'] = record('process_isolation_verified', proof)
    return proof


def verify_launcher_optout():
    # This must be inherited from before the PowerShell launcher starts. The
    # operator must also check its public CanSendTelemetry property is False;
    # setting this variable inside an already-running shell is insufficient.
    if os.environ.get('POWERSHELL_TELEMETRY_OPTOUT', '').lower() not in {'1', 'true', 'yes'}:
        raise RuntimeError('Launcher PowerShell telemetry is not opted out; restart the local runtime after setting the official user environment variable')


if __name__ == '__main__':
    proof = verify_process_isolation()
    print(json.dumps({'verified': True, 'receipt': proof['receipt'],
                      'remaining_gpu_seconds': proof['preflight']['remaining_gpu_seconds'],
                      'training_started': False}, indent=2))
