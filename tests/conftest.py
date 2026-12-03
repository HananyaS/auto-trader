"""Test-session setup.

Pin OpenMP/BLAS to one thread before any test imports sklearn/numpy: HistGradientBoosting's
OpenMP workers busy-wait, so concurrent processes (e.g. a background power run) oversubscribe the
cores and slow everything 10-100x. Single-threaded tests are also deterministic. setdefault keeps
any explicit override from the environment.
"""

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
