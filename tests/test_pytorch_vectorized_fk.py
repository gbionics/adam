# SPDX-FileCopyrightText: Generative Bionics S.R.L.
# SPDX-License-Identifier: LicenseRef-GenerativeBionics-AllRightsReserved

import mujoco
import pytest
import torch
from conftest import get_robot_model_path

from adam.pytorch import KinDynComputations

_MIXED_MJCF = """
<mujoco><compiler angle="radian"/><worldbody>
  <body name="b0"><freejoint/><geom type="sphere" size="0.1"/>
    <body name="b1" pos="0.12 -0.05 0.3" euler="0.2 -0.3 0.4">
      <joint name="j_rev1" type="hinge" axis="0.3 0.4 0.8660254"/>
      <geom type="sphere" size="0.05"/>
      <body name="b2" pos="-0.1 0.2 0.15" euler="-0.1 0.25 -0.2">
        <joint name="j_pris" type="slide" axis="0.6 0.8 0.0"/>
        <geom type="sphere" size="0.05"/>
        <body name="b3" pos="0.05 0.07 -0.1" euler="0.3 0.1 -0.5">
          <geom type="sphere" size="0.05"/>
          <body name="b4" pos="0.2 -0.1 0.05" euler="-0.2 0.1 0.3">
            <joint name="j_rev2" type="hinge" axis="0 1 0"/>
            <geom type="sphere" size="0.05"/>
            <body name="b5" pos="0 0.1 0.2" euler="0.1 0.2 0.3">
              <joint name="j_unact" type="hinge" axis="1 0 0"/>
              <geom type="sphere" size="0.05"/>
            </body>
          </body>
        </body>
      </body>
    </body>
  </body>
</worldbody></mujoco>
"""


def _one_joint_robot(axis=1, *, device="cpu", dtype=torch.float64):
    urdf = f"""
    <robot name="one_joint">
      <link name="base"/>
      <link name="tip">
        <inertial>
          <origin xyz="0 0 0"/>
          <mass value="1"/>
          <inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/>
        </inertial>
      </link>
      <joint name="spin" type="continuous">
        <parent link="base"/>
        <child link="tip"/>
        <axis xyz="0 0 {axis}"/>
      </joint>
    </robot>
    """
    return KinDynComputations(urdf, ["spin"], device=device, dtype=dtype)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("analytical_backward", [False, True])
def test_link_poses_autocast_backward(device, analytical_backward):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    kd = _one_joint_robot(device=device, dtype=torch.float32)
    H = torch.eye(4, device=device, requires_grad=True)
    q = torch.tensor([0.7], device=device, requires_grad=True)
    amp_dtype = torch.bfloat16 if device == "cpu" else torch.float16
    with torch.autocast(device, dtype=amp_dtype):
        value = kd.link_poses(H, q, analytical_backward=analytical_backward)["tip"][
            0, 0
        ]
        ref = kd.rbdalgos.link_poses(H, q)["tip"].array[0, 0]

    gradients = torch.autograd.grad(value, (H, q))
    expected = torch.autograd.grad(ref, (H, q))
    for grad, ref_grad in zip(gradients, expected):
        torch.testing.assert_close(grad, ref_grad)


def test_link_poses_root_is_not_rounded_by_autocast():
    kd = _one_joint_robot(dtype=torch.float32)
    H = torch.eye(4)
    H[0, 3] = 1.001
    q = torch.tensor([0.7])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        root = kd.link_poses(H, q)["base"]
    assert root.dtype == torch.float32
    torch.testing.assert_close(root, H, atol=0, rtol=0)


@pytest.mark.parametrize("analytical_backward", [False, True])
def test_link_poses_allows_inplace_edit_of_returned_pose(analytical_backward):
    kd = _one_joint_robot()
    H = torch.eye(4, dtype=torch.float64)
    q = torch.tensor([0.7], dtype=torch.float64, requires_grad=True)
    tip = kd.link_poses(H, q, analytical_backward=analytical_backward)["tip"]
    tip.add_(1.0)
    ref = kd.rbdalgos.link_poses(H, q)["tip"].array
    torch.testing.assert_close(
        torch.autograd.grad(tip.square().sum(), q)[0],
        torch.autograd.grad((ref + 1.0).square().sum(), q)[0],
    )


def test_link_poses_supports_higher_derivatives_and_jacrev():
    kd = _one_joint_robot()
    H = torch.eye(4, dtype=torch.float64)
    q = torch.tensor([0.7], dtype=torch.float64, requires_grad=True)

    def pose_element(joints):
        return kd.link_poses(H, joints)["tip"][0, 0]

    derivative = torch.autograd.grad(pose_element(q), q, create_graph=True)[0]
    second_derivative = torch.autograd.grad(derivative.sum(), q)[0]
    torch.testing.assert_close(second_derivative, -q.cos())
    torch.testing.assert_close(torch.func.jacrev(pose_element)(q), -q.sin())


@pytest.mark.parametrize("analytical_backward", [False, True])
def test_link_poses_non_unit_axis_gradient(analytical_backward):
    kd = _one_joint_robot(axis=2)
    H = torch.eye(4, dtype=torch.float64)
    q = torch.tensor([0.7], dtype=torch.float64, requires_grad=True)
    value = kd.link_poses(H, q, analytical_backward=analytical_backward)["tip"][1, 0]
    ref = kd.rbdalgos.link_poses(H, q)["tip"].array[1, 0]
    torch.testing.assert_close(value, ref)
    torch.testing.assert_close(
        torch.autograd.grad(value, q)[0], torch.autograd.grad(ref, q)[0]
    )


@pytest.mark.parametrize("root_link", [None, "b2", "b4"])
@pytest.mark.parametrize("batch_shape", [(), (4,), (2, 3)])
def test_vectorized_link_poses_values_and_gradcheck(root_link, batch_shape):
    mj_model = mujoco.MjModel.from_xml_string(_MIXED_MJCF)
    kd = KinDynComputations.from_mujoco_model(
        mj_model,
        joints_name_list=["j_rev1", "j_pris", "j_rev2"],
        root_link=root_link,
        device="cpu",
        dtype=torch.float64,
    )

    torch.manual_seed(0)
    H = torch.randn(*batch_shape, 4, 4, dtype=torch.float64)
    H[..., 3, :] = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float64)
    q = torch.randn(*batch_shape, kd.NDoF, dtype=torch.float64)

    poses = kd.link_poses(H, q)
    H_flat = H.reshape(-1, 4, 4)
    q_flat = q.reshape(-1, kd.NDoF)
    for idx in range(H_flat.shape[0]):
        ref = {
            name: val.array
            for name, val in kd.rbdalgos.link_poses(H_flat[idx], q_flat[idx]).items()
        }
        assert tuple(poses.keys()) == tuple(ref.keys())
        for name, ref_H in ref.items():
            assert torch.allclose(
                poses[name].reshape(-1, 4, 4)[idx], ref_H, atol=1e-12, rtol=1e-12
            )

    H_gc = H.clone().requires_grad_(True)
    q_gc = q.clone().requires_grad_(True)

    def _fn(H_in, q_in):
        out = kd.link_poses(H_in, q_in, analytical_backward=True)
        return torch.stack(list(out.values()), dim=-3)

    assert torch.autograd.gradcheck(_fn, (H_gc, q_gc), eps=1e-6, atol=1e-6, rtol=1e-5)


_STICKBOT_JOINTS = [
    "torso_pitch",
    "l_shoulder_pitch",
    "l_elbow",
    "r_shoulder_pitch",
    "r_elbow",
    "l_hip_pitch",
    "l_knee",
    "r_hip_pitch",
    "r_knee",
]


# StickBot branches at the root (legs) and torso (arms, head); the other
# joints stay unactuated, so branching and unactuated paths are both covered.
@pytest.mark.parametrize("root_link", [None, "l_ankle_2"])
def test_link_poses_branching_tree_matches_reference(root_link):
    kd = KinDynComputations(
        get_robot_model_path("StickBot"),
        _STICKBOT_JOINTS,
        root_link=root_link,
        device="cpu",
        dtype=torch.float64,
    )
    torch.manual_seed(0)
    H = torch.randn(3, 4, 4, dtype=torch.float64)
    H[..., 3, :] = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float64)
    q = torch.randn(3, kd.NDoF, dtype=torch.float64)

    ref = {k: v.array for k, v in kd.rbdalgos.link_poses(H, q).items()}
    poses = kd.link_poses(H, q)
    assert tuple(poses.keys()) == tuple(ref.keys())
    for name in ref:
        torch.testing.assert_close(poses[name], ref[name], atol=1e-12, rtol=1e-12)

    weights = torch.randn(len(ref), 4, 4, dtype=torch.float64)
    H_g = H.clone().requires_grad_(True)
    q_g = q.clone().requires_grad_(True)

    def _grads(analytical_backward):
        out = kd.link_poses(H_g, q_g, analytical_backward=analytical_backward)
        if analytical_backward:
            grad_fn = list(out.values())[-1].grad_fn.next_functions[0][0]
            assert type(grad_fn).__name__ == "_VectorizedFKFunctionBackward"
        stacked = torch.stack(list(out.values()), dim=-3)
        return torch.autograd.grad((stacked * weights).sum(), (H_g, q_g))

    for grad, ref_grad in zip(_grads(True), _grads(False)):
        torch.testing.assert_close(grad, ref_grad, atol=1e-10, rtol=1e-10)


# 1.000000001 mimics rounded URDF axes (norm off by ~1e-9) that must stay eligible.
@pytest.mark.parametrize("axis", [1, 1.000000001])
def test_link_poses_uses_analytical_backward_when_requested(axis):
    kd = _one_joint_robot(axis=axis)
    H = torch.eye(4, dtype=torch.float64)
    q = torch.tensor([0.7], dtype=torch.float64, requires_grad=True)
    poses = kd.link_poses(H, q, analytical_backward=True)
    assert type(poses["tip"].grad_fn.next_functions[0][0]).__name__ == (
        "_VectorizedFKFunctionBackward"
    )
    ref = kd.rbdalgos.link_poses(H, q)["tip"].array[1, 0]
    torch.testing.assert_close(
        torch.autograd.grad(poses["tip"][1, 0], q)[0],
        torch.autograd.grad(ref, q)[0],
    )


def test_vectorized_link_poses_set_root_link_and_zero_dof():
    mj_model = mujoco.MjModel.from_xml_string(_MIXED_MJCF)
    kd = KinDynComputations.from_mujoco_model(
        mj_model,
        joints_name_list=["j_rev1", "j_pris", "j_rev2"],
        device="cpu",
        dtype=torch.float64,
    )
    kd.set_root_link("b4")
    H = torch.eye(4, dtype=torch.float64)
    q = torch.tensor([0.2, -0.3, 0.4], dtype=torch.float64)
    poses = kd.link_poses(H, q)
    ref = {k: v.array for k, v in kd.rbdalgos.link_poses(H, q).items()}
    assert tuple(poses.keys()) == tuple(ref.keys())
    for name in ref:
        assert torch.allclose(poses[name], ref[name], atol=1e-12, rtol=1e-12)

    single_xml = (
        '<mujoco><worldbody><body name="only"><freejoint/>'
        '<geom type="sphere" size="0.1"/></body></worldbody></mujoco>'
    )
    kd0 = KinDynComputations.from_mujoco_model(
        mujoco.MjModel.from_xml_string(single_xml),
        joints_name_list=[],
        device="cpu",
        dtype=torch.float64,
    )
    H0 = torch.eye(4, dtype=torch.float64, requires_grad=True)
    q0 = torch.empty(0, dtype=torch.float64, requires_grad=True)
    poses0 = kd0.link_poses(H0, q0)
    assert list(poses0.keys()) == ["only"]
    assert torch.allclose(poses0["only"], H0)
    poses0["only"].sum().backward()
    assert torch.allclose(H0.grad, torch.ones(4, 4, dtype=torch.float64))
