import idyntree.bindings
import urdf_parser_py.urdf

from adam.core.backends import to_numpy
from adam.model.description import FixedJoint, Joint, Link, PrismaticJoint, RevoluteJoint
from adam.model.model import Model
from adam.model.visuals import (
    BoxVisualGeometry,
    CylinderVisualGeometry,
    EmbeddedMeshVisualGeometry,
    MeshVisualGeometry,
    SphereVisualGeometry,
    Visual,
)


def _to_sequence(x) -> list[float]:
    """Coerce array-like objects and wrappers to a flat Python list of floats."""
    return to_numpy(x).ravel().tolist()


def _to_scalar(x) -> float:
    """Coerce a scalar-like object or wrapper to a Python float."""
    return float(to_numpy(x).flat[0])


def to_idyntree_solid_shape(
    visual: urdf_parser_py.urdf.Visual | Visual,
) -> idyntree.bindings.SolidShape:
    """
    Args:
        visual (urdf_parser_py.urdf.Visual): the visual to convert

    Returns:
        iDynTree.SolidShape: the iDynTree solid shape
    """
    visual_position = idyntree.bindings.Position.FromPython(
        _to_sequence(visual.origin.xyz)
    )
    visual_rotation = idyntree.bindings.Rotation.RPY(*_to_sequence(visual.origin.rpy))
    visual_transform = idyntree.bindings.Transform()
    visual_transform.setRotation(visual_rotation)
    visual_transform.setPosition(visual_position)
    material_name = (
        visual.material.name
        if visual.material is not None and getattr(visual.material, "name", None)
        else (getattr(visual, "name", None) or "visual")
    )
    material = idyntree.bindings.Material(material_name)
    rgba = None
    if visual.material is not None:
        if getattr(visual.material, "color", None) is not None:
            rgba = visual.material.color.rgba
        elif getattr(visual.material, "rgba", None) is not None:
            rgba = visual.material.rgba
    if rgba is not None:
        color = idyntree.bindings.Vector4()
        for idx in range(4):
            color[idx] = rgba[idx]
        material.setColor(color)

    if isinstance(visual.geometry, (urdf_parser_py.urdf.Box, BoxVisualGeometry)):
        output = idyntree.bindings.Box()
        output.setX(visual.geometry.size[0])
        output.setY(visual.geometry.size[1])
        output.setZ(visual.geometry.size[2])
    elif isinstance(
        visual.geometry, (urdf_parser_py.urdf.Cylinder, CylinderVisualGeometry)
    ):
        output = idyntree.bindings.Cylinder()
        output.setRadius(visual.geometry.radius)
        output.setLength(visual.geometry.length)
    elif isinstance(
        visual.geometry, (urdf_parser_py.urdf.Sphere, SphereVisualGeometry)
    ):
        output = idyntree.bindings.Sphere()
        output.setRadius(visual.geometry.radius)
    elif isinstance(visual.geometry, (urdf_parser_py.urdf.Mesh, MeshVisualGeometry)):
        output = idyntree.bindings.ExternalMesh()
        output.setFilename(visual.geometry.filename)
        output.setScale(visual.geometry.scale)
    elif isinstance(visual.geometry, EmbeddedMeshVisualGeometry):
        raise NotImplementedError(
            "Embedded mesh visuals are not supported by iDynTree conversion."
        )
    else:
        raise NotImplementedError(
            f"The visual type {visual.geometry.__class__} is not supported"
        )

    output.setLink_H_geometry(visual_transform)
    output.setMaterial(material)
    return output


def to_idyntree_link(
    link: Link,
) -> tuple[idyntree.bindings.Link, list[idyntree.bindings.SolidShape]]:
    """
    Args:
        link (Link): the link to convert

    Returns:
        A tuple containing the iDynTree link and the iDynTree solid shapes
    """
    output = idyntree.bindings.Link()
    inertia_matrix = to_numpy(link.inertial.inertia.matrix)
    inertia_rotation = idyntree.bindings.Rotation.RPY(
        *_to_sequence(link.inertial.origin.rpy)
    )
    idyn_spatial_rotational_inertia = idyntree.bindings.RotationalInertia()
    for i in range(3):
        for j in range(3):
            idyn_spatial_rotational_inertia.setVal(i, j, float(inertia_matrix[i, j]))
    rotated_inertia = inertia_rotation * idyn_spatial_rotational_inertia
    idyn_spatial_inertia = idyntree.bindings.SpatialInertia()
    com_position = idyntree.bindings.Position.FromPython(
        _to_sequence(link.inertial.origin.xyz)
    )
    idyn_spatial_inertia.fromRotationalInertiaWrtCenterOfMass(
        _to_scalar(link.inertial.mass),
        com_position,
        rotated_inertia,
    )
    output.setInertia(idyn_spatial_inertia)

    return output, [to_idyntree_solid_shape(v) for v in link.visuals]


def to_idyntree_joint(
    joint: Joint, parent_index: int, child_index: int
) -> idyntree.bindings.IJoint:
    """
    Args:
        joint (Joint): the joint to convert
        parent_index (int): the parent link index
        child_index (int): the child link index
    Returns:
        iDynTree.bindings.IJoint: the iDynTree joint
    """

    rest_position = idyntree.bindings.Position.FromPython(
        _to_sequence(joint.origin.xyz)
    )
    rest_rotation = idyntree.bindings.Rotation.RPY(*_to_sequence(joint.origin.rpy))
    rest_transform = idyntree.bindings.Transform()
    rest_transform.setRotation(rest_rotation)
    rest_transform.setPosition(rest_position)

    match joint:
        case FixedJoint():
            return idyntree.bindings.FixedJoint(
                parent_index, child_index, rest_transform
            )
        case RevoluteJoint(axis=joint_axis, continuous=continuous):
            direction = idyntree.bindings.Direction(*_to_sequence(joint_axis))
            axis = idyntree.bindings.Axis()
            axis.setDirection(direction)
            axis.setOrigin(idyntree.bindings.Position.Zero())
            output = idyntree.bindings.RevoluteJoint()
            output.setAttachedLinks(parent_index, child_index)
            output.setRestTransform(rest_transform)
            output.setAxis(axis, child_index, parent_index)
            if joint.limit is not None and not continuous:
                output.setPosLimits(
                    0, _to_scalar(joint.limit.lower), _to_scalar(joint.limit.upper)
                )
            return output
        case PrismaticJoint(axis=joint_axis):
            direction = idyntree.bindings.Direction(*_to_sequence(joint_axis))
            axis = idyntree.bindings.Axis()
            axis.setDirection(direction)
            axis.setOrigin(idyntree.bindings.Position.Zero())
            output = idyntree.bindings.PrismaticJoint()
            output.setAttachedLinks(parent_index, child_index)
            output.setRestTransform(rest_transform)
            output.setAxis(axis, child_index, parent_index)
            if joint.limit is not None:
                output.setPosLimits(
                    0, _to_scalar(joint.limit.lower), _to_scalar(joint.limit.upper)
                )
            return output
        case _:
            raise NotImplementedError(f"The joint type {joint.type} is not supported")


def to_idyntree_model(model: Model) -> idyntree.bindings.Model:
    """
    Args:
        model (Model): the model to convert

    Returns:
        iDynTree.Model: the iDynTree model
    """

    output = idyntree.bindings.Model()
    output_visuals = []
    links_map = {}

    for node in model.tree:
        link, visuals = to_idyntree_link(node.link)
        link_index = output.addLink(node.name, link)
        assert output.isValidLinkIndex(link_index)
        assert link_index == len(output_visuals)
        output_visuals.append(visuals)
        links_map[node.name] = link_index

    for i, visuals in enumerate(output_visuals):
        output.visualSolidShapes().clearSingleLinkSolidShapes(i)
        for visual in visuals:
            output.visualSolidShapes().addSingleLinkSolidShape(i, visual)

    for node in model.tree:
        for j in node.arcs:
            assert j.name not in model.frames
            joint = to_idyntree_joint(j, links_map[j.parent], links_map[j.child])
            joint_index = output.addJoint(j.name, joint)
            assert output.isValidJointIndex(joint_index)

    frames_list = [f + "_fixed_joint" for f in model.frames]
    for name in model.joints:
        if name in frames_list:
            joint = model.joints[name]
            frame_position = idyntree.bindings.Position.FromPython(
                _to_sequence(joint.origin.xyz)
            )
            frame_transform = idyntree.bindings.Transform()
            frame_transform.setRotation(
                idyntree.bindings.Rotation.RPY(*_to_sequence(joint.origin.rpy))
            )
            frame_transform.setPosition(frame_position)
            frame_name = joint.name.replace("_fixed_joint", "")

            ok = output.addAdditionalFrameToLink(
                joint.parent,
                frame_name,
                frame_transform,
            )
            assert ok

    model_reducer = idyntree.bindings.ModelLoader()
    model_reducer.loadReducedModelFromFullModel(output, model.actuated_joints)
    output_reduced = model_reducer.model().copy()

    assert output_reduced.isValid()
    return output_reduced
