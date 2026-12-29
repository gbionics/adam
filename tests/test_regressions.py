"""Small models covering cases that the robots of the other tests do not include."""

import casadi as cs
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from adam.casadi import KinDynComputations as CasadiKinDyn
from adam.casadi.inverse_kinematics import InverseKinematics, RotationError
from adam.numpy import KinDynComputations
from adam.parametric.numpy import KinDynComputationsParametric

INERTIAL = """<inertial><mass value="1"/>
<inertia ixx="1" iyy="1" izz="1" ixy="0" ixz="0" iyz="0"/></inertial>"""


def _urdf(
    joint_type="revolute",
    limit='<limit lower="-1" upper="2" effort="3" velocity="4"/>',
    visual="",
    joint_origin='<origin xyz="0 0 1"/>',
    child="child",
    extra="",
) -> str:
    return f"""<robot name="robot">{extra}
    <link name="base">{INERTIAL}{visual}</link>
    <link name="{child}">{INERTIAL}</link>
    <joint name="joint" type="{joint_type}">
      <parent link="base"/><child link="{child}"/>{joint_origin}
      <axis xyz="0 1 0"/>{limit}
    </joint></robot>"""


# --- Model ---


def test_continuous_joint_with_limit_element_is_unbounded():
    urdf = _urdf("continuous", '<limit effort="3" velocity="4"/>')
    limit = KinDynComputations(urdf).model.joints["joint"].limit
    assert limit.lower == -2 * np.pi and limit.upper == 2 * np.pi
    assert (limit.effort, limit.velocity) == (3, 4)


def test_duplicate_joint_names_are_rejected():
    with pytest.raises(ValueError, match="Duplicate"):
        KinDynComputations(_urdf(), ["joint", "joint"])


def test_actuated_joints_without_a_moving_model():
    with pytest.warns(UserWarning, match="are fixed"):
        kindyn = KinDynComputations(_urdf("fixed", ""), ["joint"])
    assert kindyn.forward_kinematics("child", np.eye(4), [0.0])[2, 3] == 1.0
    with pytest.raises(ValueError, match="floating"):
        KinDynComputations(_urdf("floating", ""))
    assert KinDynComputations(_urdf("floating", ""), []).NDoF == 0


def test_ignored_mimic_joint_warns():
    mimic = '<limit lower="-1" upper="1" effort="1" velocity="1"/><mimic joint="a"/>'
    with pytest.warns(UserWarning, match="mimic"):
        KinDynComputations(_urdf(limit=mimic))


def test_material_defined_at_robot_level():
    kindyn = KinDynComputations(
        _urdf(
            visual='<visual><geometry><sphere radius="1"/></geometry>'
            '<material name="blue"/></visual>',
            extra='<material name="blue"><color rgba="0 0 1 1"/></material>',
        )
    )
    assert kindyn.model.links["base"].visuals[0].material.rgba == (0, 0, 1, 1)


@pytest.mark.parametrize("backend", ["numpy", "casadi", "pytorch"])
def test_empty_list_of_joint_positions(backend):
    module = pytest.importorskip(f"adam.{backend}")
    kindyn = module.KinDynComputations(_urdf(), [])
    assert kindyn.mass_matrix(np.eye(4), []).shape == (6, 6)


def test_batch_of_joint_positions_on_the_base_link():
    kindyn = KinDynComputations(_urdf())
    q = np.zeros((5, 1))
    assert kindyn.forward_kinematics("base", np.eye(4), q).shape == (5, 4, 4)
    poses = kindyn.link_poses(np.eye(4), q)
    assert {pose.shape for pose in poses.values()} == {(5, 4, 4)}


# --- Inverse kinematics ---


def _ik(urdf: str) -> InverseKinematics:
    settings = {"ipopt": {"print_level": 0}, "print_time": False}
    ik = InverseKinematics(urdf, ["joint"], solver_settings=settings)
    ik.add_target_pose("base", weight=100.0)
    ik.add_target_orientation("child")
    return ik


def _aim(ik: InverseKinematics, angle: float) -> None:
    ik.update_target_orientation("child", Rotation.from_euler("y", angle).as_matrix())


@pytest.mark.parametrize(
    "urdf",
    [_urdf("continuous", '<limit effort="3" velocity="4"/>'), _urdf("continuous", "")],
)
def test_ik_moves_continuous_joints(urdf):
    ik = _ik(urdf)
    _aim(ik, 0.5)
    ik.solve()
    _, q = ik.get_solution()
    assert q.shape == (1,)
    assert q == pytest.approx([0.5], abs=1e-3)


def test_ik_supports_infinite_limits():
    ik = InverseKinematics(
        _urdf("prismatic", ""), ["joint"], solver_settings={"ipopt.print_level": 0}
    )
    ik.add_target_pose("base", weight=100.0)
    ik.add_target_position("child")
    ik.update_target_position("child", np.array([0.0, 3.0, 1.0]))
    ik.solve()
    assert ik.get_solution()[1] == pytest.approx([3.0], abs=1e-3)


def test_ik_joint_limits_are_replaced():
    ik = _ik(_urdf(limit='<limit lower="-0.1" upper="0.1" effort="1" velocity="1"/>'))
    ik.set_joint_limits([-1.0], [1.0])
    _aim(ik, 0.5)
    ik.solve()
    assert ik.get_solution()[1] == pytest.approx([0.5], abs=1e-3)

    ik = _ik(_urdf())
    ik.set_joint_limit("joint", -0.2, 0.2)
    _aim(ik, 0.5)
    ik.solve()
    assert ik.get_solution()[1] == pytest.approx([0.2], abs=1e-3)


def test_ik_initial_guess_after_the_first_solution():
    ik = _ik(_urdf())
    guesses = []
    solve = ik.opti.solve

    def record_guess_and_solve():
        guesses.append(ik.opti.debug.value(ik.joint_pos, ik.opti.initial()))
        return solve()

    ik.opti.solve = record_guess_and_solve
    _aim(ik, 0.5)
    ik.solve()
    assert ik.get_opti().stats()["success"]
    solution = ik.get_solution()[1][0]
    ik.solve()
    ik.set_initial_guess(np.eye(4), np.array([0.123]))
    ik.solve()
    assert guesses == pytest.approx([0.0, solution, 0.123])


def test_ik_reset():
    ik = _ik(_urdf())
    _aim(ik, 0.5)
    ik.solve()
    ik.set_initial_guess(np.eye(4), np.array([0.123]))
    ik.reset()
    with pytest.raises(RuntimeError):
        ik.get_solution()
    initial = ik.opti.debug.value(ik.joint_pos, ik.opti.initial())
    assert initial == pytest.approx(0.0)
    ik.solve()  # The targets are kept.
    assert ik.get_solution()[1] == pytest.approx([0.5], abs=1e-3)


@pytest.mark.parametrize(
    "weight, rotation_weight", [(2.0, None), (2.0, 5.0), (2.0, 0.0)]
)
def test_ik_pose_target_weights(weight, rotation_weight):
    ik = InverseKinematics(_urdf(), ["joint"])
    ik.add_target_pose("base", weight=weight, rotation_weight=rotation_weight)
    angle = 0.5
    R = Rotation.from_euler("z", angle).as_matrix()
    ik.update_target_pose("base", np.array([0.0, 3.0, 0.0]), R)
    cost = ik.opti.debug.value(ik.cost_terms[0], ik.opti.initial())
    expected_weight = weight if rotation_weight is None else rotation_weight
    expected = weight * 9.0 + expected_weight * 2 * (1 - np.cos(angle))
    assert cost == pytest.approx(expected)


@pytest.mark.parametrize("angle", [0.0, 1e-4, 0.5, 2.0, 3.1])
@pytest.mark.parametrize("rotation_error", RotationError)
def test_ik_rotation_error(rotation_error, angle):
    ik = InverseKinematics(_urdf(), ["joint"])
    ik.add_target_orientation("base", weight=3.0, rotation_error=rotation_error)
    R = Rotation.from_rotvec(angle * np.array([0.6, 0.0, 0.8])).as_matrix()
    ik.update_target_orientation("base", R)
    is_chordal = rotation_error is RotationError.CHORDAL
    expected = 2 * (1 - np.cos(angle)) if is_chordal else angle**2
    hessian, gradient = cs.hessian(ik.cost_terms[0], ik.base_quat)
    cost, gradient, hessian = (
        ik.opti.debug.value(x, ik.opti.initial())
        for x in (ik.cost_terms[0], cs.densify(gradient), cs.densify(hessian))
    )
    assert cost == pytest.approx(3.0 * expected, abs=1e-8)
    assert np.isfinite(gradient).all() and np.isfinite(hessian).all()


@pytest.mark.parametrize("as_soft_constraint", [True, False])
@pytest.mark.parametrize("rotation_error", RotationError)
def test_ik_solves_with_each_rotation_error(rotation_error, as_soft_constraint):
    ik = InverseKinematics(_urdf(), ["joint"])
    ik.add_target_pose("base", weight=100.0, rotation_error=rotation_error)
    ik.add_target_orientation(
        "child", as_soft_constraint=as_soft_constraint, rotation_error=rotation_error
    )
    _aim(ik, 0.5)
    ik.solve()
    assert ik.get_solution()[1] == pytest.approx([0.5], abs=1e-3)


def test_ik_regularization_terms_share_the_target():
    ik = InverseKinematics(_urdf(), ["joint"])
    ik.add_target_pose("base")
    ik.add_joint_regularization(1.0)
    ik.add_joint_regularization(1.0)
    ik.update_joint_regularization(np.array([0.5]))
    ik.solve()
    assert ik.get_solution()[1] == pytest.approx([0.5], abs=1e-3)


def test_ik_regularization_cannot_be_added_after_the_first_solution():
    ik = _ik(_urdf())
    ik.solve()
    with pytest.raises(RuntimeError):
        ik.add_joint_regularization()


# --- Parametric models ---


def _parametric(shape: str, center: float, joint: float, rpy="0 0 0"):
    urdf = _urdf(
        visual=f'<visual><origin xyz="0 0 {center}" rpy="{rpy}"/>'
        f"<geometry>{shape}</geometry></visual>",
        joint_origin=f'<origin xyz="0 0 {joint}"/>',
    )
    return KinDynComputationsParametric(urdf, ["joint"], ["base"])


BOX, SPHERE = '<box size="0.1 0.2 1"/>', '<sphere radius="0.5"/>'


@pytest.mark.parametrize(
    "shape, center, joint, scaled_joint",
    [
        (BOX, 0.5, 1.0, 2.0),
        (BOX, -0.5, -1.0, -2.0),
        # The end closer to the link origin is fixed, and so are the joints on it.
        (BOX, 0.5, -0.1, -0.1),
        (BOX, -0.5, 0.0, 0.0),
        # The surface of a sphere moves on both sides.
        (SPHERE, 0.0, 0.5, 1.0),
        (SPHERE, 0.0, -0.5, -1.0),
    ],
)
def test_parametric_child_joint_follows_the_link(shape, center, joint, scaled_joint):
    kindyn = _parametric(shape, center, joint)
    for multiplier, expected in ((1.0, joint), (2.0, scaled_joint)):
        H = kindyn.forward_kinematics("child", np.eye(4), [0.0], [multiplier], [1.0])
        assert H[2, 3] == pytest.approx(expected)


@pytest.mark.parametrize(
    "rpy", ["0 0 0", "0 1.5707963267948966 0", "1.5707963267948966 0 0", "0.1 0.06 1"]
)
def test_parametric_cylinder_inertia_is_rotated_once(rpy):
    kindyn = _parametric('<cylinder radius="0.1" length="1"/>', 0.0, 1.0, rpy)
    link = kindyn._at([1.0], [1.0]).model.links["base"]
    mass = np.pi * 0.1**2
    radial, axial = mass * (3 * 0.1**2 + 1) / 12, mass * 0.1**2 / 2
    R = Rotation.from_euler("xyz", [float(x) for x in rpy.split()]).as_matrix()
    expected = R @ np.diag([radial, radial, axial]) @ R.T
    np.testing.assert_allclose(link.spatial_inertia()[3:, 3:], expected, atol=1e-12)


def test_parametric_link_without_origins():
    urdf = _urdf(visual=f"<visual><geometry>{BOX}</geometry></visual>", joint_origin="")
    kindyn = KinDynComputationsParametric(urdf, ["joint"], ["base"])
    H = kindyn.forward_kinematics("child", np.eye(4), [0.0], [1.0], [1.0])
    np.testing.assert_allclose(H, np.eye(4))


# --- MuJoCo ---


@pytest.fixture(params=["hinge", "slide"])
def mj_model(request):
    mujoco = pytest.importorskip("mujoco")
    return mujoco.MjModel.from_xml_string(f"""
    <mujoco><compiler angle="radian"/>
      <asset><material name="red" rgba="1 0 0 1"/></asset>
      <worldbody><body name="base"><freejoint/>
        <geom size=".1" material="red"/>
        <body name="tip" pos="0 0 1" euler="0.1 0.2 0.3">
          <joint name="j1" type="{request.param}" axis="0 1 0" ref="0.5" pos=".1 0 .2"/>
          <joint name="j2" axis="1 0 0" ref="-0.3" pos="0 .1 .2"/>
          <geom size=".1" pos=".3 0 0"/>
        </body></body></worldbody>
      <actuator><motor name="m2" joint="j2"/><motor name="m1" joint="j1"/></actuator>
    </mujoco>""")


def test_mujoco_joint_reference(mj_model):
    import mujoco

    data = mujoco.MjData(mj_model)
    data.qpos[:7] = [0, 0, 0, 1, 0, 0, 0]
    data.qpos[7:] = [0.9, 0.2]
    mujoco.mj_forward(mj_model, data)
    kindyn = KinDynComputations.from_mujoco_model(mj_model)
    H = kindyn.forward_kinematics("tip", np.eye(4), data.qpos[7:])
    np.testing.assert_allclose(H[:3, 3], data.body("tip").xpos, atol=1e-10)
    np.testing.assert_allclose(H[:3, :3].ravel(), data.body("tip").xmat, atol=1e-10)


def test_mujoco_joints_of_the_root_body_warn():
    mujoco = pytest.importorskip("mujoco")
    mj_model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
      <body name="cart"><joint name="slide" type="slide"/><geom size=".1"/>
        <body name="pole"><joint name="hinge"/><geom size=".1"/></body>
      </body></worldbody></mujoco>""")
    with pytest.warns(UserWarning, match="slide"):
        kindyn = KinDynComputations.from_mujoco_model(mj_model)
    assert kindyn.model.actuated_joints == ["hinge"]


def test_mujoco_actuators_select_their_joints(mj_model):
    kindyn = KinDynComputations.from_mujoco_model(mj_model, use_mujoco_actuators=True)
    assert kindyn.model.actuated_joints == ["j2", "j1"]


def test_mujoco_visuals_use_the_material_color(mj_model):
    links = KinDynComputations.from_mujoco_model(mj_model).model.links
    assert links["base"].visuals[0].material.rgba == (1, 0, 0, 1)


# --- Conversions ---


def test_idyntree_conversion_enables_the_limits():
    pytest.importorskip("idyntree.bindings")
    from adam.model.conversions.idyntree import to_idyntree_model

    model = to_idyntree_model(KinDynComputations(_urdf()).model)
    joint = model.getJoint(0)
    assert joint.hasPosLimits()
    assert (joint.getMinPosLimit(0), joint.getMaxPosLimit(0)) == (-1, 2)


@pytest.fixture
def usd_stage():
    pytest.importorskip("pxr")
    from adam.model.conversions.usd import model_to_usd_stage

    return model_to_usd_stage(KinDynComputations(_urdf(child="child-1")).model)


def test_usd_conversion_preserves_names_invalid_in_usd(usd_stage):
    model = KinDynComputations.from_usd_stage(usd_stage).model
    assert set(model.links) == {"base", "child-1"}
    assert model.actuated_joints == ["joint"]


def test_usd_scaled_frame(usd_stage):
    from pxr import Gf, UsdGeom

    tool = UsdGeom.Xform.Define(usd_stage, "/Robot/base/tool")
    tool.AddRotateXOp().Set(40.0)
    tool.AddScaleOp().Set(Gf.Vec3f(2, 3, 0.5))
    kindyn = KinDynComputations.from_usd_stage(usd_stage)
    H = kindyn.forward_kinematics("tool", np.eye(4), [0.0])
    expected = Rotation.from_euler("x", 40, degrees=True).as_matrix()
    np.testing.assert_allclose(H[:3, :3], expected, atol=1e-6)


def test_usd_visuals_skip_inherited_guides_and_empty_meshes(usd_stage):
    from pxr import UsdGeom

    group = UsdGeom.Xform.Define(usd_stage, "/Robot/base/collisions")
    group.CreatePurposeAttr("guide")
    UsdGeom.Sphere.Define(usd_stage, "/Robot/base/collisions/sphere")
    UsdGeom.Mesh.Define(usd_stage, "/Robot/base/empty")
    links = KinDynComputations.from_usd_stage(usd_stage).model.links
    assert links["base"].visuals == []


def test_usd_visuals_use_the_material_color(usd_stage):
    from pxr import Sdf, UsdGeom, UsdShade

    def add_visual(name, display_color=None):
        sphere = UsdGeom.Sphere.Define(usd_stage, f"/Robot/base/{name}")
        if display_color is not None:
            sphere.CreateDisplayColorAttr([display_color])
        return sphere.GetPrim()

    def bind_material(prim, connect_to_texture=False):
        material = UsdShade.Material.Define(usd_stage, f"/{prim.GetName()}_material")
        shader = UsdShade.Shader.Define(usd_stage, material.GetPath().AppendChild("s"))
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(0.5)
        diffuse = shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
        if connect_to_texture:
            texture = UsdShade.Shader.Define(
                usd_stage, material.GetPath().AppendChild("texture")
            )
            texture.CreateIdAttr("UsdUVTexture")
            diffuse.ConnectToSource(
                texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
            )
        else:
            color = material.CreateInput("color", Sdf.ValueTypeNames.Color3f)
            color.Set((0.21404114, 0.0, 1.0))  # Linear value of sRGB (0.5, 0, 1).
            diffuse.ConnectToSource(color)
        material.CreateSurfaceOutput().ConnectToSource(
            shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
        )
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)

    bind_material(add_visual("material", display_color=(0, 1, 0)))
    bind_material(add_visual("texture", display_color=(0, 1, 0)), True)
    add_visual("display_color", display_color=(0, 1, 0))
    add_visual("no_color")

    kindyn = KinDynComputations.from_usd(usd_stage)
    materials = {v.name: v.material for v in kindyn.model.links["base"].visuals}
    assert materials["material"].rgba == pytest.approx((0.5, 0, 1, 0.5), abs=1e-6)
    assert materials["texture"].rgba == (0, 1, 0, 1)
    assert materials["display_color"].rgba == (0, 1, 0, 1)
    assert materials["no_color"] is None


# --- Visualization ---


def test_visualizer_accepts_casadi_column_vectors():
    pytest.importorskip("viser")
    from adam.visualization import Visualizer

    visualizer = Visualizer(CasadiKinDyn(_urdf()), port=8097)
    try:
        visualizer.update(cs.DM.eye(4), cs.DM([0.1]))
    finally:
        visualizer.close()
