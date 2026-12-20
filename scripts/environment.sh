# Source this file from a Bash shell. Override any path before sourcing.
export CDP_HOME="${CDP_HOME:-/data/linadi/datasets/CDP}"
export CDP_SCRATCH="${CDP_SCRATCH:-/scratch/users/linadi/projects/cdp}"
export CDP_CACHE="${CDP_CACHE:-/scratch/users/linadi/cache/cdp}"
export CDP_ENV="${CDP_ENV:-/scratch/users/linadi/conda_envs/cdp_py312}"
export PATH="$CDP_ENV/bin:$PATH" TMPDIR="$CDP_SCRATCH"
export CONDA_PKGS_DIRS="$CDP_CACHE/conda" UV_CACHE_DIR="$CDP_CACHE/uv"
export XDG_CACHE_HOME="$CDP_CACHE" MPLCONFIGDIR="$CDP_CACHE/matplotlib"
export NUMBA_CACHE_DIR="$CDP_CACHE/numba"
export PYTHONPYCACHEPREFIX="$CDP_CACHE/bytecode" RUFF_CACHE_DIR="$CDP_CACHE/ruff"
export PYTEST_ADDOPTS="${PYTEST_ADDOPTS:--o \"cache_dir=$CDP_CACHE/pytest\"}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
