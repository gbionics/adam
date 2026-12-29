Algorithms
==========

This page collects the formulation of the algorithms implemented in adam, with the notation used in the code. They are the ones of Featherstone [F]_, extended to a floating base with the three velocity representations of :doc:`concepts`. The same equations run on all the backends: the code is in ``adam/core/rbd_algorithms.py``.

.. list-table::
   :header-rows: 1
   :widths: 30 45 25

   * - Quantity
     - Algorithm
     - Cost
   * - ``forward_kinematics``, ``jacobian``, ``jacobian_dot``
     - Recursion on the path from the frame to the base
     - :math:`O(d)`
   * - ``inverse_dynamics``, ``bias_force``, ``coriolis_term``, ``gravity_term``
     - Recursive Newton-Euler (RNEA)
     - :math:`O(n)`
   * - ``mass_matrix``
     - Composite Rigid Body (CRBA)
     - :math:`O(n d)`
   * - ``centroidal_momentum_matrix``, ``CoM_jacobian``
     - Composite inertias
     - :math:`O(n)`
   * - ``aba``
     - Articulated Body (ABA)
     - :math:`O(n)`

:math:`n` is the number of joints and :math:`d` the depth of the kinematic tree.

Notation
--------

The conventions are the ones of the `iDynTree theory <https://github.com/gbionics/idyntree/blob/master/doc/theory.md>`_ and of Traversaro [T]_. The symbols of the recursions, such as :math:`S_i`, :math:`p(i)` and :math:`p^A_i`, are the ones of Featherstone [F]_.

.. list-table::
   :widths: 25 75

   * - :math:`W, B, F`
     - World, base, and target frame. The world is the inertial frame
   * - :math:`E`
     - Frame in which the velocities are expressed, given by the velocity representation. For a frame :math:`L` it is :math:`L` (body-fixed), :math:`W[L]` (mixed: origin of :math:`L`, orientation of :math:`W`) or :math:`W` (inertial-fixed)
   * - :math:`p(i)`
     - Parent of body :math:`i`. Body 0 is the base, and :math:`p(i) < i`
   * - :math:`{}^A H_B`
     - Homogeneous transform from :math:`B` to :math:`A`, with the rotation :math:`{}^A R_B` and the position :math:`{}^A o_B` of the origin of :math:`B`
   * - :math:`{}^A X_B`
     - Motion transform from :math:`B` to :math:`A`. For the bodies, :math:`X_i = {}^i X_{p(i)}`
   * - :math:`{}^A \mathrm{v}_{W,B}`
     - Twist of :math:`B` with respect to :math:`W`, in the coordinates of :math:`A`. See :doc:`concepts` for its definition in each representation
   * - :math:`s, \dot{s}, \ddot{s}, \tau`
     - Joint positions, velocities, accelerations and torques
   * - :math:`\mathrm{v}_i, a_i, f_i`
     - Twist, acceleration and force of body :math:`i`, always in its own coordinates: :math:`\mathrm{v}_i = {}^i \mathrm{v}_{W,i}`
   * - :math:`\nu = ({}^E \mathrm{v}_{W,B}, \dot{s})`
     - Velocity of the system. Its derivative :math:`\dot{\nu} = ({}^E \dot{\mathrm{v}}_{W,B}, \ddot{s})` contains the derivatives of the components of :math:`{}^E \mathrm{v}_{W,B}`
   * - :math:`S_i`
     - Motion subspace of joint :math:`i`, a constant :math:`6 \times 1` vector in the child frame
   * - :math:`I_i`
     - Spatial inertia of body :math:`i`
   * - :math:`x^\wedge`
     - Skew-symmetric matrix of a 3-vector: :math:`x^\wedge y = x \times y`
   * - :math:`\mathrm{v}^\wedge`
     - :math:`4 \times 4` matrix of a twist: :math:`\begin{bmatrix} \omega^\wedge & v \\ 0 & 0 \end{bmatrix}`

Spatial Algebra
---------------

Twists :math:`\mathrm{v} = (v, \omega)` and wrenches :math:`(f, \mu)` have the **linear part first**. Featherstone puts the angular part first, hence the blocks of his matrices are swapped.

Twists are transformed by

.. math::

    {}^A X_B = \begin{bmatrix} R & o^\wedge R \\ 0 & R \end{bmatrix}, \qquad
    {}^B X_A = {}^A X_B^{-1}
        = \begin{bmatrix} R^\top & -R^\top o^\wedge \\ 0 & R^\top \end{bmatrix}

with :math:`R = {}^A R_B` and :math:`o = {}^A o_B`, and wrenches by the transpose of the opposite transform, since the power does not depend on the frame:

.. math::

    {}^A f = {}^B X_A^\top \, {}^B f

This matrix is the one that iDynTree calls :math:`{}_A X^B`.

The cross products of a twist with another twist and with a wrench are

.. math::

    \begin{bmatrix} v_1 \\ \omega_1 \end{bmatrix} \times
    \begin{bmatrix} v_2 \\ \omega_2 \end{bmatrix} =
    \begin{bmatrix} \omega_1 \times v_2 + v_1 \times \omega_2 \\ \omega_1 \times \omega_2 \end{bmatrix},
    \qquad
    \begin{bmatrix} v \\ \omega \end{bmatrix} \times^*
    \begin{bmatrix} f \\ \mu \end{bmatrix} =
    \begin{bmatrix} \omega \times f \\ v \times f + \omega \times \mu \end{bmatrix}

The spatial inertia of a link with mass :math:`m`, center of mass :math:`c` and rotational inertia :math:`I_c` at the center of mass, in the axes of the link, is

.. math::

    I = \begin{bmatrix} m 1_3 & -m c^\wedge \\ m c^\wedge & I_c - m c^\wedge c^\wedge \end{bmatrix}

**Representations.** The algorithms run in body coordinates. Only the base and the target frame are converted to the representation :math:`E`, with the transform :math:`{}^E X_L` of a frame :math:`L` with pose :math:`{}^W H_L = (R, o)`:

.. list-table::
   :header-rows: 1

   * - Representation
     - :math:`{}^E X_L`
     - :math:`{}^E \dot{X}_L`
   * - Body-fixed
     - :math:`1_6`
     - :math:`0`
   * - Mixed
     - :math:`\begin{bmatrix} R & 0 \\ 0 & R \end{bmatrix}`
     - :math:`\begin{bmatrix} \omega^\wedge R & 0 \\ 0 & \omega^\wedge R \end{bmatrix}`
   * - Inertial-fixed
     - :math:`\begin{bmatrix} R & o^\wedge R \\ 0 & R \end{bmatrix}`
     - :math:`\begin{bmatrix} \omega^\wedge & v^\wedge \\ 0 & \omega^\wedge \end{bmatrix} {}^E X_L`

where :math:`(v, \omega)` is the twist of :math:`L` in the same representation.

Model
-----

**Joints.** Every joint is described by its transform at zero :math:`H_0` and by its motion subspace :math:`S`, which is :math:`(0, a)` for a revolute joint of unit axis :math:`a` and :math:`(a, 0)` for a prismatic one:

.. math::

    {}^{p(i)} H_i(s) = H_0 \, e^{S^\wedge s}, \qquad
    X_i(s) = e^{-(S \times) s} \, X(H_0)^{-1}

:math:`S^\wedge` and :math:`S \times` are the :math:`4 \times 4` and :math:`6 \times 6` matrices of the twist. Both exponentials have a closed form. With :math:`A` the matrix multiplying :math:`s` in the exponent,

.. math::

    e^{A s} &= 1 + \sin(s) A + (1 - \cos(s)) A^2 & \text{(revolute)} \\
    e^{A s} &= 1 + s A & \text{(prismatic)}

**Bodies.** The links connected by joints that are not actuated do not move with respect to each other. When the model is built they are lumped in a single body, so that each body except the base is moved by one joint:

.. math::

    I_i = \sum_{l \in \text{body } i} {}^l X_i^\top \, I_l \, {}^l X_i

**Change of the root link.** The joints between the new and the old root are traversed in the opposite direction. The inverse of a joint transform has the same form, thus the algorithms do not change:

.. math::

    H(s)^{-1} = H_0^{-1} \, e^{S'^\wedge s}, \qquad S' = -X(H_0) S

Kinematics
----------

**Forward kinematics.** The transforms of the joints are multiplied along the path from the base to the body :math:`b` holding the frame:

.. math::

    {}^W H_F = {}^W H_B \Big( \prod_{i \in \text{path}(b)} {}^{p(i)} H_i(s_i) \Big) \, {}^b H_F

**Jacobian.** The body-fixed velocity of the frame is the sum of the contributions of the base and of the joints on the path [L]_:

.. math::

    {}^F \mathrm{v}_{W,F} = {}^F X_B \, {}^B \mathrm{v}_{W,B} + \sum_{i \in \text{path}(b)} {}^F X_i S_i \dot{s}_i

Hence, in the representation :math:`E`,

.. math::

    {}^E \mathrm{v}_{W,F} = J \nu, \qquad
    J = {}^E X_F \, {}^F J, \qquad
    {}^F J = \begin{bmatrix} {}^F X_B \, {}^B X_E & \cdots & {}^F X_i S_i & \cdots \end{bmatrix}

The columns of the joints that are not on the path are zero.

**Derivative of the Jacobian.** By the product rule

.. math::

    \dot{J} &= {}^E \dot{X}_F \, {}^F J + {}^E X_F \, {}^F \dot{J} \\
    {}^F \dot{J} &= \begin{bmatrix}
        {}^F \dot{X}_B \, {}^B X_E + {}^F X_B \, {}^B \dot{X}_E & \cdots &
        {}^F \mathrm{v}_{F,i} \times {}^F X_i S_i & \cdots \end{bmatrix}

where :math:`{}^F \mathrm{v}_{F,i}` is the velocity of body :math:`i` **relative to the frame**, in the coordinates of the frame, and :math:`{}^F \dot{X}_B = ({}^F \mathrm{v}_{F,B} \times) \, {}^F X_B`. Walking from the frame to the base,

.. math::

    {}^F \mathrm{v}_{F,b} = 0, \qquad {}^F \mathrm{v}_{F,p(i)} = {}^F \mathrm{v}_{F,i} - {}^F X_i S_i \dot{s}_i

.. note::

    With the absolute velocity of body :math:`i` in place of the relative one, each column would miss a term :math:`-{}^F \mathrm{v}_{W,F} \times {}^F J_k`. Their sum :math:`-{}^F \mathrm{v}_{W,F} \times {}^F J \nu = -{}^F \mathrm{v}_{W,F} \times {}^F \mathrm{v}_{W,F}` is zero: the product :math:`\dot{J} \nu` would still be right, but not the matrix.

Equations of Motion
-------------------

.. math::

    M(q) \dot{\nu} + C(q, \nu) \nu + g(q) = \begin{bmatrix} 0 \\ \tau \end{bmatrix} + \sum_k J_k^\top f_k

:math:`f_k` is the external wrench applied to the frame :math:`k`, in the same representation as its velocity. The terms :math:`h(q, \nu) = C(q, \nu) \nu + g(q)` are the bias forces.

The algorithms below receive the external wrenches in body coordinates:

.. math::

    f^{ext}_i = \sum_{k \in \text{body } i} {}^{E_k} X_i^\top f_k

Inverse Dynamics: RNEA
----------------------

Given the accelerations, it computes the forces producing them ([F]_, chapter 5).

**1. Base.** Gravity is replaced by an acceleration of the base in the opposite direction:

.. math::

    \mathrm{v}_0 &= {}^B X_E \, {}^E \mathrm{v}_{W,B} = {}^B \mathrm{v}_{W,B} \\
    a_0 &= {}^B X_E \, ({}^E \dot{\mathrm{v}}_{W,B} - {}^E \dot{X}_B \, \mathrm{v}_0) - {}^B g

The term with :math:`{}^E \dot{X}_B` comes from the derivative of :math:`{}^E \mathrm{v}_{W,B} = {}^E X_B \, {}^B \mathrm{v}_{W,B}`.

**2. Outward pass**, for :math:`i = 1, \dots, n`:

.. math::

    \mathrm{v}_i &= X_i \mathrm{v}_{p(i)} + S_i \dot{s}_i \\
    a_i &= X_i a_{p(i)} + \mathrm{v}_i \times S_i \dot{s}_i + S_i \ddot{s}_i

**3. Forces on each body**, for :math:`i = 0, \dots, n`:

.. math::

    f_i = I_i a_i + \mathrm{v}_i \times^* I_i \mathrm{v}_i - f^{ext}_i

**4. Inward pass**, for :math:`i = n, \dots, 1`:

.. math::

    \tau_i &= S_i^\top f_i \\
    f_{p(i)} &\mathrel{+}= X_i^\top f_i

**5. Force on the base:** :math:`{}^E f_B = {}^B X_E^\top f_0`, which is zero if the motion is feasible without other wrenches.

The other terms of the equations of motion are special cases:

.. list-table::
   :header-rows: 1

   * - Term
     - Accelerations
     - Velocities
     - Gravity
   * - Bias forces :math:`h(q, \nu)`
     - 0
     - :math:`\nu`
     - :math:`g`
   * - Coriolis term :math:`C(q, \nu) \nu`
     - 0
     - :math:`\nu`
     - 0
   * - Gravity term :math:`g(q)`
     - 0
     - 0
     - :math:`g`

Mass Matrix: CRBA
-----------------

The kinetic energy is :math:`\frac{1}{2} \nu^\top M \nu`. The joint :math:`i` moves its whole subtree as a single rigid body, whose inertia is the composite inertia :math:`I^c_i` ([F]_, chapter 6).

**1. Composite inertias**, starting from :math:`I^c_i = I_i`, for :math:`i = n, \dots, 1`:

.. math::

    I^c_{p(i)} \mathrel{+}= X_i^\top I^c_i X_i

**2. Blocks of the matrix**, for :math:`i = 0, \dots, n`. The base is a joint with six degrees of freedom and :math:`S_0 = {}^B X_E`:

.. math::

    F = I^c_i S_i, \qquad M_{ii} = S_i^\top F

then, going from :math:`j = i` to the base,

.. math::

    F \leftarrow X_j^\top F, \qquad j \leftarrow p(j), \qquad M_{ji} = M_{ij}^\top = S_j^\top F

The blocks of joints on different branches are zero.

Centroidal Momentum and Center of Mass
--------------------------------------

The composite inertias also give the momentum about the origin of the base, in base coordinates, without computing the mass matrix:

.. math::

    h_B = P \nu, \qquad
    P = \begin{bmatrix} I^c_0 \, {}^B X_E & \cdots & {}^i X_B^\top I^c_i S_i & \cdots \end{bmatrix}

:math:`I^c_0` is the inertia of the whole robot, whose blocks contain its mass :math:`m` and the center of mass :math:`c` in base coordinates. Moving the momentum to the center of mass gives the centroidal momentum matrix [O]_

.. math::

    h_G = J_{cm} \nu, \qquad
    J_{cm} = \begin{bmatrix} \bar{R} & 0 \\ 0 & \bar{R} \end{bmatrix}
        \begin{bmatrix} 1_3 & 0 \\ -c^\wedge & 1_3 \end{bmatrix} P

with :math:`\bar{R} = {}^W R_B`, or the identity in the body-fixed representation. The linear momentum is :math:`m {}^W \dot{o}_G`, thus the Jacobian of the center of mass comes from the linear rows of :math:`P`:

.. math::

    {}^W o_G = \frac{1}{m} \sum_l m_l \, {}^W H_l \begin{bmatrix} c_l \\ 1 \end{bmatrix}, \qquad
    {}^W \dot{o}_G = J_G \nu, \qquad J_G = \frac{1}{m} \, {}^W R_B \, P_{lin}

The velocity of the center of mass is always in world coordinates.

Forward Dynamics: ABA
---------------------

Given the torques, it computes the accelerations without inverting the mass matrix ([F]_, chapters 7 and 9). The force needed to accelerate a body, with its subtree free to move, is linear in its acceleration:

.. math::

    f_i = I^A_i a_i + p^A_i

:math:`I^A_i` is the articulated inertia and :math:`p^A_i` the bias force.

**1. Outward pass.** The velocities :math:`\mathrm{v}_i` are the ones of the RNEA, and

.. math::

    c_i = \mathrm{v}_i \times S_i \dot{s}_i, \qquad I^A_i = I_i, \qquad
    p^A_i = \mathrm{v}_i \times^* I_i \mathrm{v}_i - f^{ext}_i

**2. Inward pass**, for :math:`i = n, \dots, 1`. The first line projects on the joint, the second removes the motion that the joint leaves free, the third adds the result to the parent:

.. math::

    U_i &= I^A_i S_i, \qquad D_i = S_i^\top U_i, \qquad u_i = \tau_i - S_i^\top p^A_i \\
    I^a_i &= I^A_i - U_i D_i^{-1} U_i^\top, \qquad p^a_i = p^A_i + I^a_i c_i + U_i D_i^{-1} u_i \\
    I^A_{p(i)} &\mathrel{+}= X_i^\top I^a_i X_i, \qquad p^A_{p(i)} \mathrel{+}= X_i^\top p^a_i

**3. Base.** No other force acts on it, hence

.. math::

    a_0 = -(I^A_0)^{-1} p^A_0

**4. Outward pass**, for :math:`i = 1, \dots, n`:

.. math::

    a'_i &= X_i a_{p(i)} + c_i \\
    \ddot{s}_i &= D_i^{-1} (u_i - U_i^\top a'_i) \\
    a_i &= a'_i + S_i \ddot{s}_i

**5. Gravity and representation.** A uniform gravity accelerates the whole robot in the same way, thus it is added only to the base, together with the change of representation:

.. math::

    {}^E \dot{\mathrm{v}}_{W,B} = {}^E X_B (a_0 + {}^B g) + {}^E \dot{X}_B \, \mathrm{v}_0

References
----------

.. [F] \R. Featherstone, *Rigid Body Dynamics Algorithms*, Springer, 2008. `DOI <https://doi.org/10.1007/978-1-4899-7560-7>`__
.. [O] \D. E. Orin, A. Goswami, S.-H. Lee, *Centroidal dynamics of a humanoid robot*, Autonomous Robots, 2013. `DOI <https://doi.org/10.1007/s10514-013-9341-4>`__
.. [L] \G. L'Erario, *Optimization and Control Methods for Jet Powered Aerial Humanoid Robotics*, PhD thesis, University of Manchester, 2023, section 1.2. `PDF <https://pure.manchester.ac.uk/ws/portalfiles/portal/356236474/FULL_TEXT.PDF>`__, `GitHub <https://github.com/Giulero/lerario-phd-thesis>`__
.. [T] \S. Traversaro, *Modelling, Estimation and Identification of Humanoid Robots Dynamics*, PhD thesis, 2017. `PDF <https://traversaro.github.io/traversaro-phd-thesis/traversaro-phd-thesis.pdf>`__
