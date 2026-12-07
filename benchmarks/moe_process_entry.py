"""Bootstrap the copied interpreter with the original local DLL directories.

No PATH, proxy, system configuration or installed dependency is modified.
Model phases require the dedicated process-isolation verifier before ML imports.
"""
import os
from pathlib import Path
import runpy
import sys


def main():
    base = Path('C:/Users/10537/miniconda3')
    handles = [os.add_dll_directory(str(p)) for p in
               (base, base / 'Library/bin', base / 'DLLs') if p.is_dir()]
    try:
        module = 'benchmarks.moe_process_setup'
        if len(sys.argv) > 1 and sys.argv[1] == 'verify':
            if len(sys.argv) != 2:
                raise SystemExit('verify takes no additional arguments')
            module = 'benchmarks.moe_process_run'
        elif len(sys.argv) > 1 and sys.argv[1] == 'run':
            sys.argv[1] = '--process-isolated'
            module = 'benchmarks.run_offline'
        runpy.run_module(module, run_name='__main__')
    finally:
        for handle in reversed(handles):
            handle.close()


if __name__ == '__main__':
    main()
