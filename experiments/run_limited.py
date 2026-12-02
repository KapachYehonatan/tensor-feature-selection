"""Run an experiment module in a memory-capped systemd scope and log its output.

The scope has MemoryMax=200G and no swap, so a runaway job is killed instead of
taking the shared server down. Native math libraries use the experiment's number of
threads: EXPERIMENT.workers of the module, or --workers N if given.

Usage (long jobs):
    setsid nohup .venv/bin/python -m experiments.run_limited experiments.main_comparison > /dev/null 2>&1 < /dev/null &
The log is outputs/<experiment>/logs/<start time>.log.
"""
from datetime import datetime
from importlib import import_module
from pathlib import Path
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[1]
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                    "NUMBA_NUM_THREADS")


def thread_count(module, arguments):
    """Threads for the run: the --workers argument if given, else the module's EXPERIMENT.workers.

    Args:
        module: Experiment module name.
        arguments: Arguments forwarded to the module.

    Returns:
        Number of threads.
    """
    if "--workers" in arguments:
        return int(arguments[arguments.index("--workers") + 1])
    return import_module(module).EXPERIMENT.workers


def main():
    """Launch `python -m <module> [arguments]` under systemd-run and wait for it."""
    module, arguments = sys.argv[1], sys.argv[2:]
    workers = thread_count(module, arguments)
    logs = PROJECT / "outputs" / module.removeprefix("experiments.") / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    log = logs / f"{datetime.now():%Y-%m-%d_%H%M%S}.log"
    command = ["systemd-run", "--user", "--scope", "--quiet", "-p", "MemoryMax=200G", "-p", "MemorySwapMax=0",
               "env", *[f"{name}={workers}" for name in THREAD_VARIABLES],
               sys.executable, "-u", "-m", module, *arguments]
    with log.open("w") as handle:
        process = subprocess.Popen(command, cwd=PROJECT, stdout=handle, stderr=subprocess.STDOUT)
        print(f"{module}: PID {process.pid}, {workers} threads, log {log}", flush=True)
        sys.exit(process.wait())


if __name__ == "__main__":
    main()
