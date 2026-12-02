"""Checks of the benchmark script; run with ``pytest benchmarks`` (not part of CI)."""

import subprocess
from pathlib import Path

import numpy as np
import pytest
from benchmark_dynamics import NumpyBackend, environment_info, parse_args

LIBRARY_DIR = Path(__file__).resolve().parents[1] / "src" / "adam"

URDF = """<?xml version="1.0"?>
<robot name="pendulum">
  <link name="base">
    <inertial><origin xyz="0 0 0" rpy="0 0 0"/><mass value="1"/><inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/></inertial>
  </link>
  <link name="arm">
    <inertial><origin xyz="0 0 0" rpy="0 0 0"/><mass value="1"/><inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/></inertial>
  </link>
  <joint name="j1" type="revolute">
    <parent link="base"/><child link="arm"/>
    <origin xyz="0 0 1" rpy="0 0 0"/><axis xyz="0 1 0"/>
    <limit lower="-3" upper="3" effort="1" velocity="1"/>
  </joint>
</robot>
"""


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
    kd = NumpyBackend(args)._kin_dyn(URDF, ["j1"])

    result = kd.mass_matrix(np.eye(4), np.zeros(1))

    assert result.dtype == np.dtype(dtype)


def test_benchmark_records_benchmark_and_library_revisions():
    info = environment_info()

    library_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=LIBRARY_DIR, text=True
    ).strip()

    assert info["benchmark_commit"] == library_commit
    assert info["library_commit"] == library_commit
    assert info["library_path"].endswith("/src/adam/__init__.py")
