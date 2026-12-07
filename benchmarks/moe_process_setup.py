"""Prepare and verify process-only networking isolation; never starts ML.

The dedicated executable is a byte-identical local copy, with an explicit
Python path. Existing packages/checkpoints are reused. The system proxy,
adapters, approval settings and other applications are not reconfigured.
"""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
from datetime import datetime, timezone

from benchmarks import moe_wfp as wfp
from benchmarks.local_moe import BASE_PYTHON, OUT, PYTHON, ROOT, firewall, is_admin, read, record

RUNTIME = wfp.PROGRAM.parent
IDENTITY = RUNTIME / 'identity.json'
RUNTIME_FILES = ('python.exe', 'python3.dll', 'python313.dll', 'vcruntime140.dll',
                 'vcruntime140_1.dll', 'vcruntime140_threads.dll')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def python_path_text():
    base = BASE_PYTHON.parent
    return '\n'.join(str(p) for p in (
        base / 'python313.zip', base / 'DLLs', base / 'Lib', base,
        PYTHON.parent.parent / 'Lib/site-packages', base / 'Lib/site-packages', ROOT,
    )) + '\n'


def native_image():
    value = ctypes.create_unicode_buffer(32768)
    if not ctypes.windll.kernel32.GetModuleFileNameW(None, value, len(value)):
        raise ctypes.WinError()
    return Path(value.value).resolve()


def verify_runtime():
    identity = read(IDENTITY)
    if set(identity['files']) != set(RUNTIME_FILES):
        raise RuntimeError('Dedicated runtime identity is incomplete')
    for name in RUNTIME_FILES:
        expected = identity['files'][name]
        if sha(RUNTIME / name) != expected or sha(BASE_PYTHON.parent / name) != expected:
            raise RuntimeError('Dedicated runtime or its original binary changed: ' + name)
    if (RUNTIME / 'python313._pth').read_text(encoding='utf-8') != python_path_text():
        raise RuntimeError('Dedicated interpreter search path changed')
    return identity


def prepare():
    if (OUT / 'gpu_job_active.json').exists():
        raise RuntimeError('Inspect the active GPU job before changing its execution environment')
    RUNTIME.mkdir(parents=True, exist_ok=True)
    for name in RUNTIME_FILES:
        source = BASE_PYTHON.parent / name
        target = RUNTIME / name
        if target.exists() and sha(target) != sha(source):
            raise RuntimeError('Refuse to overwrite a different runtime file: ' + str(target))
        if not target.exists():
            shutil.copy2(source, target)
    path_file = RUNTIME / 'python313._pth'
    content = python_path_text()
    if path_file.exists() and path_file.read_text(encoding='utf-8') != content:
        raise RuntimeError('Refuse to overwrite a different Python search path')
    if not path_file.exists():
        path_file.write_text(content, encoding='utf-8')
    identity = {'source': str(BASE_PYTHON.parent), 'program': str(wfp.PROGRAM),
                'files': {name: sha(RUNTIME / name) for name in RUNTIME_FILES},
                'site_startup_disabled': True, 'proxy_environment_unchanged': True}
    if IDENTITY.exists() and read(IDENTITY) != identity:
        raise RuntimeError('Existing dedicated runtime manifest differs')
    if not IDENTITY.exists():
        IDENTITY.write_text(json.dumps(identity, indent=2) + '\n', encoding='utf-8')
    verify_runtime()
    return identity


def probe_local_connections():
    """Test native endpoint allocation, without transmitting any packets.

    No Python audit guard is installed: this measures native OS enforcement.
    No ML package, external address, DNS lookup or tool proxy is used.
    UDP send success is not delivery evidence. Resource-assignment filters must
    reject bind() itself with WSAEACCES for both protocols and address families.
    """
    if native_image() != wfp.PROGRAM.resolve():
        raise RuntimeError('The probe must run in the dedicated native executable')
    verify_runtime()
    cases = []
    for family, label, addresses in ((socket.AF_INET, 'ipv4', ('127.0.0.1', '0.0.0.0')),
                                     (socket.AF_INET6, 'ipv6', ('::1', '::'))):
        for address in addresses:
            for kind, protocol in ((socket.SOCK_STREAM, 'tcp'), (socket.SOCK_DGRAM, 'udp')):
                result = {'family': label, 'protocol': protocol, 'address': address,
                          'operation': 'bind', 'blocked': False, 'winerror': None}
                with socket.socket(family, kind) as client:
                    try:
                        client.bind((address, 0))
                    except OSError as exc:
                        result.update(blocked=getattr(exc, 'winerror', None) == 10013,
                                      winerror=getattr(exc, 'winerror', None), error=str(exc))
                cases.append(result)
    return {'native_image': str(native_image()), 'cases': cases,
            'probe_kind': 'native_bind_v2',
            'all_denied': all(c['blocked'] for c in cases),
            'external_connections_attempted': 0, 'application_payload_bytes': 0,
            'ml_imported': False, 'proxy_environment_unchanged': True}


def run_probe_child():
    verify_runtime()
    result = subprocess.run(
        [str(wfp.PROGRAM), '-X', 'utf8', '-m', 'benchmarks.moe_process_entry', 'probe'],
        cwd=ROOT, capture_output=True, text=True, encoding='utf-8', timeout=30,
    )
    if result.returncode:
        raise RuntimeError('Dedicated interpreter probe failed: ' + result.stderr[-2000:])
    return json.loads(result.stdout)


def assert_probe_blocked(probe):
    expected = {(f, p, a, 'bind') for f, addresses in
                (('ipv4', ('127.0.0.1', '0.0.0.0')), ('ipv6', ('::1', '::')))
                for p in ('tcp', 'udp') for a in addresses}
    cases = probe.get('cases', [])
    if (probe.get('probe_kind') != 'native_bind_v2' or len(cases) != len(expected)
            or {(x.get('family'), x.get('protocol'), x.get('address'), x.get('operation'))
                for x in cases} != expected):
        raise RuntimeError('All eight native endpoint-allocation probes are required')
    if any(x.get('winerror') != 10013 or not x.get('blocked') for x in cases):
        raise RuntimeError('Native networking is not verifiably denied; no training or shared-rule cleanup permitted')
    if Path(probe['native_image']).resolve() != wfp.PROGRAM.resolve():
        raise RuntimeError('Probe executable mismatch')


def install():
    if not is_admin():
        raise RuntimeError('Use an administrator terminal for this setup action only')
    if (OUT / 'gpu_job_active.json').exists():
        raise RuntimeError('A GPU job marker exists; setup must not run while training')
    verify_runtime()
    with wfp.Engine() as engine:
        snapshot = engine.change('install')
    probe = run_probe_child()
    # Retain the shared rules unless the new program's actual OS probes pass.
    # On failure only this project's extra blocking filters may remain installed.
    assert_probe_blocked(probe)
    receipt = {'time': datetime.now(timezone.utc).isoformat(), 'identity': read(IDENTITY),
               'snapshot': snapshot, 'probe': probe, 'training_started': False}
    receipt_path = record('process_block_ready', receipt)
    if (OUT / 'gpu_job_active.json').exists():
        raise RuntimeError('GPU job appeared; shared-rule cleanup aborted')
    removed = firewall('remove')  # Existing exact-name/group/program ownership checks.
    cleanup_path = record('shared_python_rules_removed', removed)
    return {'installed': True, 'native_probe_passed': True, 'receipt': receipt_path,
            'shared_rule_cleanup_receipt': cleanup_path, 'training_started': False}


def remove():
    if not is_admin() or (OUT / 'gpu_job_active.json').exists():
        raise RuntimeError('Removal requires administrator rights and no active GPU marker')
    verify_runtime()
    with wfp.Engine() as engine:
        result = engine.change('remove')
    return {'receipt': record('process_block_removed', result)}


def cpu_check():
    if native_image() != wfp.PROGRAM.resolve():
        raise RuntimeError('CPU compatibility check must use the dedicated native executable')
    verify_runtime()
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    from benchmarks.run_offline import configure
    configure()
    import importlib.metadata as metadata
    import torch
    import benchmarks.train_moe  # Import only: no main(), datasets or checkpoints.
    result = {'native_image': str(native_image()),
              'versions': {name: metadata.version(name) for name in ('torch', 'transformers', 'huggingface_hub')},
              'torch_path': torch.__file__, 'cuda_initialized': torch.cuda.is_initialized(),
              'weights_loaded': False, 'training_started': False, 'site_startup_disabled': bool(sys.flags.no_site)}
    if result['cuda_initialized']:
        raise RuntimeError('Unexpected CUDA initialization during the CPU-only check')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['prepare', 'probe', 'cpu-check', 'inspect', 'install', 'remove'])
    action = p.parse_args().action
    try:
        if action == 'prepare':
            value = prepare()
        elif action == 'probe':
            value = probe_local_connections()
        elif action == 'cpu-check':
            value = cpu_check()
        elif action == 'inspect':
            verify_runtime()
            with wfp.Engine() as engine:
                value = engine.inspect()
        elif action == 'install':
            value = install()
        else:
            value = remove()
    except Exception as exc:
        failure = {'action': action, 'error_type': type(exc).__name__, 'message': str(exc),
                   'training_started': False, 'proxy_environment_unchanged': True}
        try:
            failure['diagnostic_receipt'] = record('process_setup_error', failure)
        except OSError:
            pass
        print(json.dumps(failure, indent=2), file=sys.stderr)
        raise SystemExit(1) from None
    print(json.dumps(value, indent=2))


if __name__ == '__main__':
    main()
