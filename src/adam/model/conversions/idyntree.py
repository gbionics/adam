import idyntree.bindings as idyntree

from adam.core.array_ops import to_numpy, to_scalar
from adam.model.abc_factories import Joint, Link, Pose
from adam.model.model import Model
from adam.model.visuals import (
    BoxVisualGeometry,
    CylinderVisualGeometry,
    MeshVisualGeometry,
    SphereVisualGeometry,
    Visual,
)


def _to_idyntree_transform(pose: Pose) -> idyntree.Transform:
    return idyntree.Transform(
        idyntree.Rotation.RPY(*to_numpy(pose.rpy).tolist()),
        idyntree.Position(*to_numpy(pose.xyz).tolist()),
    )


def to_idyntree_solid_shape(visual: Visual) -> idyntree.SolidShape:
    """
    Args:
        visual (Visual): the visual to convert

    Returns:
        iDynTree.SolidShape: the iDynTree solid shape
    """
    geometry = visual.geometry
    match geometry:
        case BoxVisualGeometry():
            output = idyntree.Box()
            output.setX(geometry.size[0])
            output.setY(geometry.size[1])
            output.setZ(geometry.size[2])
        case CylinderVisualGeometry():
            output = idyntree.Cylinder()
            output.setRadius(geometry.radius)
            output.setLength(geometry.length)
        case SphereVisualGeometry():
            output = idyntree.Sphere()
            output.setRadius(geometry.radius)
        case MeshVisualGeometry():
            output = idyntree.ExternalMesh()
            output.setFilename(geometry.filename)
            output.setScale(geometry.scale)
        case _:
            raise NotImplementedError(
                f"{type(geometry).__name__} is not supported by the iDynTree conversion"
            )

    material = idyntree.Material(visual.name or "visual")
    if visual.material is not None and visual.material.rgba is not None:
        color = idyntree.Vector4()
        for i, channel in enumerate(visual.material.rgba):
            color[i] = channel
        material.setColor(color)
    output.setMaterial(material)
    output.setLink_H_geometry(_to_idyntree_transform(visual.origin))
    return output


def to_idyntree_link(
    link: Link,
) -> tuple[idyntree.Link, list[idyntree.SolidShape]]:
    """
    Args:
        link (Link): the link to convert

    Returns:
        A tuple containing the iDynTree link and the iDynTree solid shapes
    """
    inertia_matrix = to_numpy(link.inertial.inertia)
    inertia = idyntree.RotationalInertia()
    for i in range(3):
        for j in range(3):
            inertia.setVal(i, j, inertia_matrix[i, j])
    origin = _to_idyntree_transform(link.inertial.origin)
    spatial_inertia = idyntree.SpatialInertia()
    spatial_inertia.fromRotationalInertiaWrtCenterOfMass(
        to_scalar(link.inertial.mass),
        origin.getPosition(),
        origin.getRotation() * inertia,
    )
    output = idyntree.Link()
    output.setInertia(spatial_inertia)
    return output, [to_idyntree_solid_shape(v) for v in link.visuals]


def to_idyntree_joint(
    joint: Joint, parent_index: int, child_index: int
) -> idyntree.IJoint:
    """
    Args:
        joint (Joint): the joint to convert
        parent_index (int): the parent link index
        child_index (int): the child link index
    Returns:
        iDynTree.bindings.IJoint: the iDynTree joint
    """
    rest_transform = _to_idyntree_transform(joint.origin)
    match joint.type:
        case "fixed":
            return idyntree.FixedJoint(parent_index, child_index, rest_transform)
        case "revolute" | "continuous":
            output = idyntree.RevoluteJoint()
        case "prismatic":
            output = idyntree.PrismaticJoint()
        case _:
            raise NotImplementedError(f"The joint type {joint.type} is not supported")

    axis = idyntree.Axis(
        idyntree.Direction(*to_numpy(joint.axis).tolist()), idyntree.Position.Zero()
    )
    output.setAttachedLinks(parent_index, child_index)
    output.setRestTransform(rest_transform)
    output.setAxis(axis, child_index, parent_index)
    if joint.type != "continuous":
        output.enablePosLimits(True)
        output.setPosLimits(0, joint.limit.lower, joint.limit.upper)
    return output


def to_idyntree_model(model: Model) -> idyntree.Model:
    """
    Args:
        model (Model): the model to convert

    Returns:
        iDynTree.Model: the iDynTree model
    """
    output = idyntree.Model()
    links_visuals = []
    for node in model.tree:
        link, visuals = to_idyntree_link(node.link)
        output.addLink(node.name, link)
        links_visuals.append(visuals)

    for i, visuals in enumerate(links_visuals):
        output.visualSolidShapes().clearSingleLinkSolidShapes(i)
        for visual in visuals:
            output.visualSolidShapes().addSingleLinkSolidShape(i, visual)

    # The joints keep their original direction, also when the model is re-rooted: the base
    # is the first link added.
    for joint in model.joints.values():
        if joint.child in model.frames:
            assert output.addAdditionalFrameToLink(
                joint.parent, joint.child, _to_idyntree_transform(joint.origin)
            )
        else:
            parent, child = map(output.getLinkIndex, (joint.parent, joint.child))
            index = output.addJoint(joint.name, to_idyntree_joint(joint, parent, child))
            assert output.isValidJointIndex(index)

    model_reducer = idyntree.ModelLoader()
    model_reducer.loadReducedModelFromFullModel(output, model.actuated_joints)
    output_reduced = model_reducer.model().copy()

    assert output_reduced.isValid()
    return output_reduced
