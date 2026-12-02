Migrating from 0.6
==================

This release reorganizes adam's internals around backend-agnostic spatial objects. The
``KinDynComputations`` classes keep their interface; the changes below affect code that used
the spatial-math helpers, the model classes or ``RBDAlgorithms`` directly.

Results can change slightly (around ``1e-7``) for models whose joint axes are rounded in the
model file; see `Joint axes are normalized`_.

Backend array wrappers
----------------------

``NumpyLike``, ``JaxLike``, ``TorchLike``, ``CasadiLike`` and the ``ArrayAPI*`` classes are
removed. Every method takes and returns the backend's native arrays (NumPy, JAX, PyTorch,
CasADi ``SX``/``MX``/``DM``).

Spatial math
------------

``SpatialMath`` now only binds a backend (``math.ops``, ``math.asarray``, ``math.scalar``,
``math.skew``, ``math.cross``, ``math.mv``). The geometric functions are replaced by objects that
hold batched arrays and keep the ``SpatialMath`` they were built with:

.. code-block:: python

   import numpy as np
   from adam.core import SE3, SO3, Twist, SpatialInertia
   from adam.numpy.numpy_like import SpatialMath

   math = SpatialMath()
   pose = SE3.from_pos_rpy(np.array([0.1, 0.0, 0.2]), np.array([0.0, 0.3, 0.0]), math)
   X = pose.adjoint()            # 6x6 motion transform, as an object
   X.as_matrix(), X.inverse().as_matrix(), X.derivative(Twist(np.ones(6), math))

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - 0.6
     - Now
   * - ``math.H_from_Pos_RPY(xyz, rpy)``
     - ``SE3.from_pos_rpy(xyz, rpy, math).as_matrix()``
   * - ``math.R_from_RPY(rpy)``
     - ``SO3.from_rpy(rpy, math).as_matrix()``
   * - ``math.R_from_axis_angle(axis, q)``
     - ``SO3.from_axis_angle(axis, q, math).as_matrix()``
   * - ``math.Rx(q)`` / ``Ry`` / ``Rz``
     - ``SO3.from_axis_angle(np.array([1.0, 0.0, 0.0]), q, math).as_matrix()`` (y, z alike)
   * - ``math.homogeneous_inverse(H)``
     - ``SE3.from_matrix(H, math).inverse().as_matrix()``
   * - ``math.adjoint(H)``
     - ``SE3.from_matrix(H, math).adjoint().as_matrix()``
   * - ``math.adjoint_inverse(H)``
     - ``SE3.from_matrix(H, math).adjoint().inverse().as_matrix()``
   * - ``math.adjoint_derivative(H, v)``
     - ``SE3.from_matrix(H, math).adjoint().derivative(Twist(v, math))``
   * - ``math.adjoint_inverse_derivative(H, v)``
     - ``-Xi @ X.derivative(Twist(v, math)) @ Xi`` with ``X = SE3.from_matrix(H, math).adjoint()``
       and ``Xi = X.inverse().as_matrix()``
   * - ``math.adjoint_mixed(H)`` / ``_inverse`` / ``_derivative(H, v)``
     - ``SE3.from_matrix(H, math).rotation.adjoint()`` then ``.as_matrix()``,
       ``.inverse().as_matrix()`` or ``.derivative(Twist(v, math))``
   * - ``math.spatial_skew(v)``
     - ``Twist(v, math).cross_matrix()``
   * - ``math.spatial_skew_star(v)``
     - ``Twist(v, math).cross_force_matrix()``
   * - ``math.spatial_inertia(I, mass, com, rpy)``
     - ``SpatialInertia.from_mass_com_inertia(mass, com, I, rpy, math).as_matrix()``
   * - ``math.H_revolute_joint(xyz, rpy, axis, q)``
     - ``ScrewMotion(np.r_[np.zeros(3), axis], math).transform(q, SE3.from_pos_rpy(xyz, rpy, math)).as_matrix()``,
       or ``Joint.homogeneous(q)`` (``ScrewMotion`` is in ``adam.core.spatial_math``)
   * - ``math.H_prismatic_joint(xyz, rpy, axis, q)``
     - as above with the screw ``np.r_[axis, np.zeros(3)]``
   * - ``math.mtimes``, ``vertcat``, ``concatenate``, ``stack``, ``zeros``, ``eye``, ``sin``,
       ``cos``, ``solve``
     - the backend's own functions (``np``, ``jnp``, ``torch``, ``casadi``)

The objects return backend arrays. On CasADi, symbolic results are
:class:`~adam.casadi.CasadiTensor`; ``math.ops.output(x)`` converts them to ``SX``/``MX``.

Model classes
-------------

* ``Pose``, ``Inertia``, ``Limits``, ``Joint``, ``Inertial`` and ``Link`` moved from
  ``adam.model.abc_factories`` to ``adam.model.description``. ``from adam.model import Joint``
  keeps working; ``adam.model.abc_factories`` keeps ``ModelFactory``.
* ``Pose.get_xyz()``, ``Pose.get_rpy()`` and ``Inertia.get_matrix()`` are removed: use
  ``pose.xyz``, ``pose.rpy`` and ``inertia.matrix``.
* ``Pose.as_se3(math)`` and ``Inertial.as_spatial_inertia(math)`` give the spatial objects of a
  model description.

Joint axes are normalized
-------------------------

Joint axes within ``1e-6`` of unit length are normalized when the joint is built (model files
often round them, e.g. ``0.965926`` for ``cos(15°)``); larger deviations still raise
``ValueError``. Before, a rounded axis made the joint rotations slightly non-orthogonal and the
mass matrix disagreed with ABA. Mass matrix and bias force now match iDynTree to machine
precision on such models, which can change results around ``1e-7``.

``RBDAlgorithms``
-----------------

``RBDAlgorithms`` no longer owns the model:

.. code-block:: python

   # 0.6
   algorithms = RBDAlgorithms(model=model, math=math)
   # now: the model data built with the backend ops
   algorithms = RBDAlgorithms(model.to_model_data(ops), ops)

``algorithms.model``, ``algorithms.root_link`` and ``algorithms.set_root_link`` are removed:
use ``kin_dyn.model`` and ``kin_dyn.set_root_link(...)`` on the ``KinDynComputations`` classes.
The default frame velocity representation stays on the algorithms
(``kin_dyn.rbdalgos.frame_velocity_representation``) and is kept by ``set_root_link``.
