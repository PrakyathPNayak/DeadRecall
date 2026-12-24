"""One linear-algebra thread per process: xdist supplies the parallelism, and the matrices here are
tiny. Without this each worker starts a thread per core, and they slow one another down."""

import os

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
