"""Local, atomic files for experiments. No setup or filesystem access at import."""

import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import numpy as np


def storage_root(root=None) -> Path:
    value = root or os.getenv("CDP_HOME", "/data/linadi/datasets/CDP")
    return Path(value).expanduser().resolve()


def prepare_storage(root=None) -> Path:
    home = storage_root(root)
    for directory in (
        "datasets/original",
        "datasets/processed",
        "datasets/synthetic",
        "datasets/real_world",
        "references/matlab",
        "runs",
        "comparisons",
    ):
        (home / directory).mkdir(exist_ok=True, parents=True)
    return home


def utcnow() -> str:
    return datetime.now(UTC).isoformat()


def unique_id(prefix: str = "run") -> str:
    return f"{prefix}-{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{uuid4().hex[:16]}"


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def identity(data) -> str:
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


@contextmanager
def atomic_file(path: Path):
    """Flush to the same filesystem, replace, then sync the containing directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".tmp-", delete=False) as f:
        tmp = Path(f.name)
        try:
            yield f
            f.flush()
            os.fsync(f.fileno())
            f.close()
            os.replace(tmp, path)
            directory = os.open(path.parent, os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            tmp.unlink(missing_ok=True)


def write_text(path: Path, text: str) -> None:
    with atomic_file(path) as f:
        f.write(text.encode("utf-8"))


def write_json(path: Path, data) -> None:
    write_text(path, json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def preserve_json(path: Path, data) -> None:
    """Never replace an existing, different dataset definition or scoring target."""
    if path.exists():
        if identity(read_json(path)) != identity(data):
            raise ValueError(f"Refusing to overwrite different dataset metadata at {path}")
        return
    write_json(path, data)


def write_npz(path: Path, **arrays) -> None:
    with atomic_file(path) as f:
        np.savez_compressed(f, **arrays)


def read_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {k: archive[k] for k in archive.files}


def current_status(directory):
    """Expose a lost writer after a hard stop without rewriting the run ledger."""
    import fcntl

    path = directory / "status.json"
    status = read_json(path)
    if status["status"] == "running":
        with (directory / "logs" / "run.lock").open("rb") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return status
            status = read_json(path)
            if status["status"] == "running":
                status.update(
                    status="interrupted",
                    error="The last writer exited without a final status. Use cdp resume.",
                )
    return status
