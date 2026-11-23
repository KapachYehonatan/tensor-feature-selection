"""Run an experiment module in a memory-capped systemd scope and log its output.

The scope has MemoryMax=200G and no swap, so a runaway job is killed instead of
taking the shared server down. Native math libraries use one thread each.

Usage (long jobs):
    nohup .venv/bin/python -m experiments.run_limited experiments.main_comparison > /dev/null 2>&1 &
The log is outputs/<experiment>/logs/<start time>.log.
"""
from datetime import datetime
from pathlib import Path
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[1]
SINGLE_THREAD = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def main():
    """Launch `python -m <module> [arguments]` under systemd-run and wait for it."""
    module, arguments = sys.argv[1], sys.argv[2:]
    logs = PROJECT / "outputs" / module.removeprefix("experiments.") / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    log = logs / f"{datetime.now():%Y-%m-%d_%H%M%S}.log"
    command = ["systemd-run", "--user", "--scope", "--quiet", "-p", "MemoryMax=200G", "-p", "MemorySwapMax=0",
               "env", *[f"{name}=1" for name in SINGLE_THREAD],
               sys.executable, "-u", "-m", module, *arguments]
    with log.open("w") as handle:
        process = subprocess.Popen(command, cwd=PROJECT, stdout=handle, stderr=subprocess.STDOUT)
        print(f"{module}: PID {process.pid}, log {log}", flush=True)
        sys.exit(process.wait())


if __name__ == "__main__":
    main()
