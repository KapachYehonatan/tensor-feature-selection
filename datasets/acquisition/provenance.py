"""Provenance helpers for input export: file hashes, protocol records and completion seals.

Moved unchanged from the pre-refactor execution/cache.py; used only by acquisition.
"""
from dataclasses import asdict, is_dataclass
from importlib.metadata import version
from pathlib import Path
import hashlib
import inspect
import json
import platform

CACHE = Path(__file__).resolve().parents[2] / "cache"


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def identity(stage, inputs, settings, functions=(), files=(), software=()):
    configuration = asdict(settings) if is_dataclass(settings) else settings
    record = dict(stage=stage, inputs=inputs, settings=configuration,
                  code={f"{f.__module__}.{f.__name__}": hashlib.sha256(inspect.getsource(f).encode()).hexdigest()
                        for f in functions},
                  files={str(p): file_hash(p) for p in files},
                  software=dict(python=platform.python_version(), **{name: version(name) for name in software}))
    record = json.loads(json.dumps(record, sort_keys=True))
    signature = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
    return signature, record


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True))
    temporary.replace(path)


def complete(directory, signature):
    marker = Path(directory) / "complete.json"
    if not marker.exists():
        return False
    saved = json.loads(marker.read_text())
    if saved["signature"] != signature:
        raise ValueError(f"Incompatible stage: {directory}")
    for name, size, modified in saved["files"]:
        path = Path(directory) / name
        if not path.is_file() or (path.stat().st_size, path.stat().st_mtime_ns) != (size, modified):
            raise ValueError(f"Changed stage artifact: {path}")
    return True


def seal(directory, signature, files):
    directory = Path(directory)
    write_json(directory / "complete.json", dict(signature=signature, files=[
        (str(p.relative_to(directory)), p.stat().st_size, p.stat().st_mtime_ns) for p in files]))
