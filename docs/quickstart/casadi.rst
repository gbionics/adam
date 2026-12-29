CasADi Backend
==============

CasADi excels at symbolic computation and optimization formulation. Use it for optimal control, trajectory optimization, and code generation.

Key Features
------------

- **Symbolic Computation** – Build optimization problems symbolically
- **Both Function Types** – Direct and ``_fun()`` variants
- **Code Generation** – Export to C/Python for embedded systems

Basic Usage
-----------

.. code-block:: python

    import numpy as np
    import casadi as cs
    import adam
    from adam.casadi import KinDynComputations
    import icub_models
    
    # Load model
    model_path = icub_models.get_model_file("iCubGazeboV2_5")
    joints_name_list = [
        'torso_pitch', 'torso_roll', 'torso_yaw', 'l_shoulder_pitch',
        'l_shoulder_roll', 'l_shoulder_yaw', 'l_elbow', 'r_shoulder_pitch',
        'r_shoulder_roll', 'r_shoulder_yaw', 'r_elbow', 'l_hip_pitch', 'l_hip_roll',
        'l_hip_yaw', 'l_knee', 'l_ankle_pitch', 'l_ankle_roll', 'r_hip_pitch',
        'r_hip_roll', 'r_hip_yaw', 'r_knee', 'r_ankle_pitch', 'r_ankle_roll'
    ]
    
    kinDyn = KinDynComputations(model_path, joints_name_list)
    kinDyn.set_frame_velocity_representation(adam.Representations.MIXED_REPRESENTATION)
    
    # Define state
    w_H_b = np.eye(4)
    joints = np.ones(len(joints_name_list)) * 0.1
    
    # Numeric evaluation
    M = kinDyn.mass_matrix(w_H_b, joints)
    print(f"Mass matrix:\n{M}")


Function Variants
-----------------

CasADi provides two ways to call each function:

**Direct method (for immediate evaluation):**

.. code-block:: python

    M = kinDyn.mass_matrix(w_H_b, joints)
    J = kinDyn.jacobian('l_sole', w_H_b, joints)

**Function factory (for reusable compiled functions):**

.. code-block:: python

    M_fun = kinDyn.mass_matrix_fun()
    J_fun = kinDyn.jacobian_fun('l_sole')
    
    # Evaluate multiple times (efficient)
    M1 = M_fun(w_H_b, joints)
    M2 = M_fun(w_H_b, joints + 0.1)


Symbolic Computation
--------------------

Build optimization problems symbolically:

.. code-block:: python

    import casadi as cs
    
    # Create symbolic variables
    w_H_b_sym = cs.SX.sym('H', 4, 4)
    joints_sym = cs.SX.sym('q', len(joints_name_list))
    
    # Symbolic mass matrix
    M_fun = kinDyn.mass_matrix_fun()
    M_sym = M_fun(w_H_b_sym, joints_sym)
    
    # Build symbolic expressions
    M_trace = cs.trace(M_sym)
    trace_fun = cs.Function('trace', [w_H_b_sym, joints_sym], [M_trace])
    print(f"Trace: {trace_fun(w_H_b, joints)}")


Optimization Problem
--------------------

Setup a trajectory optimization problem:

.. code-block:: python

    import casadi as cs
    
    # Variables
    opti = cs.Opti()
    q = opti.variable(len(joints_name_list))
    q_dot = opti.variable(len(joints_name_list))
    
    # Objective: minimize the kinetic energy, with a fixed base
    M_fun = kinDyn.mass_matrix_fun()
    M = M_fun(np.eye(4), q)
    opti.minimize(0.5 * q_dot.T @ M[6:, 6:] @ q_dot)
    
    # Add constraints...
    # Solve...

**Expand the problem.** When the ``_fun()`` functions are called in a problem made of ``cs.MX`` symbols, such as the variables of ``cs.Opti``, the ``expand`` option turns it into a single ``cs.SX`` expression:

.. code-block:: python

    opti.solver('ipopt', {'expand': True})

The iterations are usually much faster, and the constraints sparser, but the problem takes longer to build. It is worth it when there are many iterations, or when the problem is solved many times, as in MPC. It does not work if the problem contains functions without a ``cs.SX`` version, such as a ``cs.Callback``.


Inverse Kinematics
------------------

adam provides an IK solver for CasADi:

.. code-block:: python

    from adam.casadi.inverse_kinematics import InverseKinematics, TargetType
    
    # Create IK solver
    ik = InverseKinematics(model_path, joints_name_list)
    
    # Add target
    ik.add_target('l_sole', target_type=TargetType.POSE, as_soft_constraint=True)
    
    # Set desired pose
    desired_pos = np.array([0.3, 0.2, 1.0])
    desired_rot = np.eye(3)
    ik.update_target('l_sole', (desired_pos, desired_rot))
    
    # Solve
    ik.solve()
    w_H_b_sol, q_sol = ik.get_solution()

The rotation of a target can have its own weight and error measure:

.. code-block:: python

    from adam.casadi.inverse_kinematics import RotationError

    ik.add_target_pose(
        'l_hand',
        weight=10.0,
        rotation_weight=1.0,
        rotation_error=RotationError.GEODESIC,
    )

``RotationError.CHORDAL``, the default, is ``2 (1 - cos(theta))``, while
``RotationError.GEODESIC`` is the squared angle ``theta^2``. They agree for small errors.
Call ``ik.reset()`` before solving for an unrelated motion, to discard the warm start.


Tips and Tricks
---------------

**Use DM for numeric results:**

.. code-block:: python

    M_fun = kinDyn.mass_matrix_fun()
    M_result = cs.DM(M_fun(w_H_b, joints))
    print(f"Numeric result: {float(M_result[0, 0])}")

**Mix symbolic and numeric:**

.. code-block:: python

    # Symbolic Jacobian
    J_sym = J_fun(w_H_b_sym, joints_sym)
    
    # Create callable function
    J_callable = cs.Function('J', [w_H_b_sym, joints_sym], [J_sym])
    
    # Evaluate numerically
    J_numeric = J_callable(w_H_b, joints)

**Generate C code:**

.. code-block:: python

    M_fun = kinDyn.mass_matrix_fun()
    M_fun.generate('mass_matrix')  # Generates mass_matrix.c


Loading from MuJoCo
-------------------

Load models from MuJoCo for symbolic optimization:

.. code-block:: python

    import mujoco
    import numpy as np
    from robot_descriptions.loaders.mujoco import load_robot_description
    from adam.casadi import KinDynComputations
    import casadi as cs
    
    # Load MuJoCo model
    mj_model = load_robot_description("g1_mj_description")
    
    # Create KinDynComputations from MuJoCo model
    kinDyn = KinDynComputations.from_mujoco_model(mj_model)
    kinDyn.set_frame_velocity_representation(adam.Representations.MIXED_REPRESENTATION)
    
    # Use in optimization
    opti = cs.Opti()
    joints = opti.variable(kinDyn.NDoF)
    
    w_H_b = np.eye(4)
    M_fun = kinDyn.mass_matrix_fun()
    M = M_fun(w_H_b, joints)
    
    # Add constraints using dynamics
    opti.minimize(cs.trace(M))
    opti.subject_to(opti.bounded(-1.0, joints, 1.0))
    opti.solver('ipopt')
    sol = opti.solve()

See :doc:`../guides/mujoco` for more details on MuJoCo integration.

Loading from OpenUSD
--------------------

Load models from OpenUSD for symbolic workflows:

.. code-block:: python

    import adam
    import casadi as cs
    from adam.casadi import KinDynComputations

    kinDyn = KinDynComputations.from_usd(
        "robot.usd",
        robot_prim_path="/Robot",
        joints_name_list=["joint_1", "joint_2"],
    )
    kinDyn.set_frame_velocity_representation(adam.Representations.MIXED_REPRESENTATION)

    M_fun = kinDyn.mass_matrix_fun()
    M = M_fun(cs.SX.eye(4), cs.SX.sym("q", kinDyn.NDoF))

See :doc:`../guides/usd` for export and conversion examples.

When to Use CasADi
------------------

✅ **Good for:**
- Optimal control (MPC, trajectory optimization)
- Symbolic formulation
- Code generation for embedded systems
- Building constraint expressions
- Trajectory planning

❌ **Not ideal for:**
- Simple numeric evaluation (NumPy is easier)
- Batching (not supported)

**See also:** :doc:`../guides/backend_selection`
