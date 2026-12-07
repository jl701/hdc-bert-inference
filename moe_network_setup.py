"""Absolute-file entry for local setup, independent of PowerShell's directory.

No elevation, proxy changes or training. The same scoped setup actions and
administrator checks in benchmarks.moe_process_setup remain in effect.
"""
from pathlib import Path
import os


if __name__ == '__main__':
    os.chdir(Path(__file__).resolve().parent)
    from benchmarks.moe_process_setup import main
    main()
