import subprocess

import numpy as np
import pytest
from batching_utils import JOINTS, URDF

from benchmarks.benchmark_dynamics import NumpyBackend, environment_info, parse_args


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_numpy_benchmark_model_uses_requested_dtype(dtype, tmp_path):
    args = parse_args(
        [
            "--backend",
            "numpy",
            "--dtype",
            dtype,
            "--output",
            str(tmp_path / "report.json"),
        ]
    )
    backend = NumpyBackend(args)
    kd = backend._kin_dyn(URDF, JOINTS)

    result = kd.mass_matrix(np.eye(4), np.zeros(len(JOINTS)))

    assert result.dtype == np.dtype(dtype)


def test_benchmark_records_benchmark_and_library_revisions():
    info = environment_info()

    library_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd="src/adam", text=True
    ).strip()

    assert info["benchmark_commit"] == library_commit
    assert info["library_commit"] == library_commit
    assert info["library_path"].endswith("/src/adam/__init__.py")
