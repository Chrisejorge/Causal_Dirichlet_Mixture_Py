"""Atomic chain checkpoints with content checksums and two valid generations."""

import hashlib
import io
import json
import os
import warnings
from importlib.metadata import version
from pathlib import Path
from zipfile import BadZipFile
from zlib import error as CompressionError

import numpy as np
import scipy

from cdp import __version__
from cdp.clustering.state import ClusterState

from .storage import atomic_file, identity, sha256, write_npz


class CheckpointError(ValueError):
    """No usable state is available."""


class IncompatibleCheckpoint(CheckpointError):
    """A valid checkpoint belongs to a different experiment or environment."""


def _signature(chain, run_identity):
    signature = dict(
        schema=1,
        version=__version__,
        numpy=np.__version__,
        scipy=scipy.__version__,
        config=identity(chain.config.to_dict()),
        data=chain.dataset_checksum,
        run=run_identity,
        chain=chain.chain_id,
        prior=identity([chain.prior.beta.tolist(), chain.prior.gamma.tolist()]),
        mc=hashlib.sha256(
            chain.prior_draws.gamma.tobytes() + chain.prior_draws.beta.tobytes()
        ).hexdigest(),
    )
    if chain.config.treatment_move_interval:
        signature["polyagamma"] = version("polyagamma")
    return signature


def _read(path):
    if sha256(path) != path.stem.split("-")[-1]:
        raise CheckpointError(f"Checksum mismatch in {path.name}")
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(str(archive["metadata"]))
        arrays = {k: archive[k] for k in archive.files if k != "metadata"}
    if not isinstance(meta, dict) or not isinstance(meta.get("signature"), dict):
        raise CheckpointError("Missing checkpoint metadata")
    if meta.get("iteration") != int(path.stem.split("-")[0]):
        raise CheckpointError("Checkpoint iteration and filename disagree")
    return meta, arrays


def _quarantine(path):
    """Exclude damaged evidence from rotation while preserving every failed payload."""
    target = path.with_suffix(".npz.corrupt")
    if target.exists():
        target = target.with_name(target.name + "-" + sha256(path))
    os.replace(path, target)


def _validate_and_apply(chain, meta, arrays, run_identity):
    expected = _signature(chain, run_identity)
    different = [key for key, value in expected.items() if meta["signature"].get(key) != value]
    if different:
        raise IncompatibleCheckpoint("Incompatible checkpoint: " + ", ".join(different))
    i, p = meta["iteration"], meta["position"]
    if not 0 <= i <= chain.config.n_iterations or p != sum(
        step <= i for step in chain.config.effect_iterations
    ):
        raise CheckpointError("Invalid saved iteration or posterior position")
    state = ClusterState(**{key: arrays[key] for key in chain.state.arrays()})
    targets = {
        **chain.state.arrays(),
        "trace": chain.trace[:i],
        "effects": chain.effects[:p],
        "acceptance": chain.acceptance[:i],
        "imputed_sum": chain.imputed_sum,
        "imputed": chain.data.x[chain.data.mask],
    }
    if arrays.keys() != targets.keys():
        raise CheckpointError("Unexpected checkpoint arrays")
    for key, target in targets.items():
        value = arrays[key]
        if (
            value.shape != target.shape
            or value.dtype != target.dtype
            or not np.isfinite(value).all()
        ):
            raise CheckpointError(f"Invalid {key} array")
    state.validate()
    moves = arrays["acceptance"]
    if (moves < 0).any() or (moves[:, :, 0] > moves[:, :, 1]).any():
        raise CheckpointError("Invalid acceptance counts")
    binary = np.where(chain.data.mask)[1] < chain.data.p_binary
    if not np.isin(arrays["imputed"][binary], [0.0, 1.0]).all():
        raise CheckpointError("Invalid imputed binary coordinate")
    if i and not np.array_equal(arrays["trace"][-1, 1:], np.r_[state.sizes, state.alpha]):
        raise CheckpointError("Final trace and cluster state disagree")
    posterior_rng = np.random.Generator(np.random.PCG64(0))
    predictive_rng = np.random.Generator(np.random.PCG64(0))
    posterior_rng.bit_generator.state = meta["rng"]
    predictive_rng.bit_generator.state = meta["predictive_rng"]
    # No mutation until the entire payload is validated.
    chain.state = state
    chain.rng = posterior_rng
    chain.predictive_rng = predictive_rng
    chain.iteration = i
    chain.position = p
    chain.data.x[chain.data.mask] = arrays["imputed"]
    chain.imputed_sum[:] = arrays["imputed_sum"]
    chain.trace[:i] = arrays["trace"]
    chain.acceptance[:i] = arrays["acceptance"]
    chain.effects[:p] = arrays["effects"]


class Checkpoints:
    def __init__(
        self,
        directory,
        interval=100,
        *,
        run_identity="",
        resume=False,
        full_directory=None,
        on_progress=None,
        stop_requested=None,
    ):
        self.directory = Path(directory)
        if type(interval) is not int or interval < 1:
            raise ValueError("Checkpoint interval must be a positive integer")
        self.interval = interval
        self.run_identity = run_identity
        self.resume = resume
        self.full_directory = full_directory
        self.on_progress = on_progress
        self.stop_requested = stop_requested
        self.recoveries = []

    def files(self, chain_id):
        return sorted((self.directory / f"chain-{chain_id:03d}").glob("*.npz"), reverse=True)

    def save(self, chain):
        chain.state.validate()
        i, p = chain.iteration, chain.position
        meta = dict(
            signature=_signature(chain, self.run_identity),
            iteration=i,
            position=p,
            rng=chain.rng.bit_generator.state,
            predictive_rng=chain.predictive_rng.bit_generator.state,
        )
        buffer = io.BytesIO()
        np.savez_compressed(
            buffer,
            metadata=json.dumps(meta),
            **chain.state.arrays(),
            trace=chain.trace[:i],
            effects=chain.effects[:p],
            acceptance=chain.acceptance[:i],
            imputed_sum=chain.imputed_sum,
            imputed=chain.data.x[chain.data.mask],
        )
        contents = buffer.getbuffer()
        digest = hashlib.sha256(contents).hexdigest()
        folder = self.directory / f"chain-{chain.chain_id:03d}"
        path = folder / f"{i:012d}-{digest}.npz"
        with atomic_file(path) as stream:
            stream.write(contents)
        # Only retire older good generations after the replacement is readable.
        _read(path)
        good = 0
        for old in self.files(chain.chain_id):
            if sha256(old) != old.stem.split("-")[-1]:
                _quarantine(old)
                continue
            good += 1
            if good > 2:
                old.unlink()
        if self.on_progress:
            self.on_progress(chain)
        return path

    def restore(self, chain):
        files = self.files(chain.chain_id)
        if not files:
            if self.resume and (self.directory / f"chain-{chain.chain_id:03d}").exists():
                raise CheckpointError(f"Missing checkpoints for chain {chain.chain_id}")
            self.save(chain)
            return
        if not self.resume:
            raise CheckpointError("Checkpoints exist. Use resume or a fresh run directory")
        errors = []
        rejected = []
        for path in files:
            try:
                _validate_and_apply(chain, *_read(path), self.run_identity)
            except IncompatibleCheckpoint:
                raise
            except (
                ValueError,
                KeyError,
                IndexError,
                TypeError,
                BadZipFile,
                CompressionError,
                OverflowError,
                OSError,
                EOFError,
            ) as error:
                errors.append(f"{path.name}: {error}")
                rejected.append(path)
                continue
            if errors:
                for invalid in rejected:
                    _quarantine(invalid)
                message = f"Recovered iteration {chain.iteration} after " + ", ".join(errors)
                warnings.warn(message, RuntimeWarning, stacklevel=2)
                self.recoveries.append(message)
            return
        raise CheckpointError("No valid checkpoint. " + " | ".join(errors))

    def __call__(self, chain):
        if self.full_directory is not None and chain.iteration in chain.config.effect_iterations:
            self._snapshot(chain)
        if self.stop_requested is not None and self.stop_requested():
            self.save(chain)
            raise KeyboardInterrupt("Experiment interrupted at a complete sweep")
        if chain.iteration % self.interval == 0 or chain.iteration == chain.config.n_iterations:
            self.save(chain)

    def _snapshot(self, chain):
        state = chain.state
        j, ell, h = (state.active(d) for d in range(3))
        labels = state.positions[np.arange(3), state.z]
        path = (
            Path(self.full_directory)
            / f"chain-{chain.chain_id:03d}"
            / f"{chain.iteration:012d}.npz"
        )
        write_npz(
            path,
            z=labels,
            beta=state.beta[j],
            sigma2=state.sigma2[j],
            gamma=state.gamma[ell],
            pi=state.pi[h],
            mean=state.mean[h],
            variance=state.variance[h],
            alpha=state.alpha,
            imputed=chain.data.x[chain.data.mask],
        )
