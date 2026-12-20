"""Code and dependency provenance, including an uncommitted checkout."""

import platform
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from threadpoolctl import threadpool_info

from cdp import __version__

from .storage import atomic_file, identity, sha256


def environment():
    names = ("numpy", "scipy", "pandas", "matplotlib", "PyYAML", "arviz-stats", "threadpoolctl")
    dependencies = {name: version(name) for name in names}
    for name in ("numba", "llvmlite", "polyagamma"):
        try:
            dependencies[name] = version(name)
        except PackageNotFoundError:
            pass
    blas = [
        {
            "library": Path(lib["filepath"]).name,
            **{
                k: lib.get(k)
                for k in ("internal_api", "architecture", "threading_layer", "version")
            },
        }
        for lib in threadpool_info()
        if lib["user_api"] == "blas"
    ]
    return dict(
        model_version=__version__,
        python=sys.version,
        executable=sys.executable,
        platform=platform.platform(),
        dependencies=dependencies,
        blas_threads=1,
        blas=sorted(blas, key=lambda lib: lib["library"]),
    )


def source_info(home):
    package = Path(__file__).resolve().parents[1]
    root = package.parents[1]
    checkout = (root / ".git").exists() and (root / "src" / "cdp").resolve() == package
    files = {str(path.relative_to(package)): path for path in package.rglob("*.py")}
    fingerprint = identity({name: sha256(path) for name, path in files.items()})
    commit = None
    changes = []
    snapshot = {f"src/cdp/{name}": path for name, path in files.items()}
    if checkout:

        def git(*args):
            return subprocess.run(
                ["git", "-C", str(root), *args], capture_output=True, text=True, check=False
            ).stdout.rstrip()

        commit = git("rev-parse", "--verify", "HEAD") or None
        changes = git(
            "status",
            "--porcelain",
            "--untracked-files=all",
            "--",
            "src",
            "pyproject.toml",
            "configs",
            "scripts",
            "tests",
            "README.md",
            "constraints",
            "examples",
            "docs/validation_protocol.md",
        ).splitlines()
        for pattern in (
            "pyproject.toml",
            "configs/**/*.yaml",
            "scripts/*.py",
            "scripts/*.sh",
            "tests/**/*.py",
            "README.md",
            "constraints/*.txt",
            "examples/*.py",
            "docs/validation_protocol.md",
        ):
            for path in root.glob(pattern):
                if not path.is_symlink() and not path.name.endswith(".local.yaml"):
                    snapshot[str(path.relative_to(root))] = path
    snapshot_id = identity({name: sha256(path) for name, path in snapshot.items()})
    archive = home / "references" / "python" / f"{snapshot_id}.zip"
    if not archive.exists():
        with (
            atomic_file(archive) as stream,
            ZipFile(stream, "w", compression=ZIP_DEFLATED) as zipped,
        ):
            for name, path in sorted(snapshot.items()):
                # A concurrent batch with identical contents must produce the same
                # archive hash, independent of file mtime and local permissions.
                zipped.writestr(ZipInfo(name), path.read_bytes(), compress_type=ZIP_DEFLATED)
    return dict(
        commit=commit,
        dirty=bool(changes) if checkout else None,
        changes=changes,
        package_sha256=fingerprint,
        archive=str(archive.relative_to(home)),
        archive_sha256=sha256(archive),
    )
