CUDA Graphs
===========

With CUDA graphs the PyTorch backend runs several times faster on NVIDIA GPUs, without changing the results. They are worth using when the same computation is repeated many times, e.g. in a simulation or while training a policy.

Why
---

The algorithms of adam visit the robot one joint at a time, so that a single call is made of hundreds of small operations. PyTorch launches them one by one from Python, and each launch often takes longer than the operation itself: the GPU spends most of the time waiting, whatever the size of the batch.

A CUDA graph is a recording of these operations. Python runs the function once while the GPU records it, then ``replay()`` repeats the whole sequence with a single command.

adam is suited to this because its operations depend on the model of the robot, and not on the values of the inputs.

Setup
-----

The examples of this page share this code:

.. code-block:: python

    import icub_models
    import torch
    from adam.pytorch import KinDynComputations

    joints_name_list = [
        'torso_pitch', 'torso_roll', 'torso_yaw', 'l_shoulder_pitch',
        'l_shoulder_roll', 'l_shoulder_yaw', 'l_elbow', 'r_shoulder_pitch',
        'r_shoulder_roll', 'r_shoulder_yaw', 'r_elbow', 'l_hip_pitch', 'l_hip_roll',
        'l_hip_yaw', 'l_knee', 'l_ankle_pitch', 'l_ankle_roll', 'r_hip_pitch',
        'r_hip_roll', 'r_hip_yaw', 'r_knee', 'r_ankle_pitch', 'r_ankle_roll'
    ]
    model_path = icub_models.get_model_file("iCubGazeboV2_5")
    kinDyn = KinDynComputations(model_path, joints_name_list, device="cuda")

    batch_size, n_dof = 1024, kinDyn.NDoF
    w_H_b = torch.eye(4, device="cuda").repeat(batch_size, 1, 1)
    joints = 0.1 * torch.ones(batch_size, n_dof, device="cuda")

Record a Function
-----------------

.. code-block:: python

    def compute():
        with torch.no_grad():
            M = kinDyn.mass_matrix(w_H_b, joints)
            J = kinDyn.jacobian('l_sole', w_H_b, joints)
            return M, J

    compute()  # the first call also initializes the GPU libraries

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        M, J = compute()

The graph always reads its inputs and writes its outputs in the same memory. To evaluate it on other values, copy them **into the recorded inputs**:

.. code-block:: python

    for _ in range(100):
        joints.copy_(torch.randn(batch_size, n_dof, device="cuda"))
        graph.replay()
        # M and J now contain the new results

.. warning::

    ``joints = new_joints`` does not work: it creates another tensor, and the graph keeps reading the old one. The outputs are overwritten by the next ``replay()``: use ``M.clone()`` to keep them.

.. warning::

    Do not use JAX on the GPU in the process that records the graphs: some recordings fail at random, with errors like ``operation failed due to a previous error during capture``. If you need both libraries, keep JAX on the CPU with ``jax.config.update("jax_platforms", "cpu")`` before its first computation.

Gradients
---------

``backward()`` cannot go through a graph recorded as above. If the function is called **once** before each ``backward()``, let PyTorch record also its gradient:

.. code-block:: python

    def torques(joints, velocities):
        base_velocity = torch.zeros(batch_size, 6, device="cuda")
        return kinDyn.bias_force(w_H_b, joints, base_velocity, velocities)[:, 6:]

    def example():
        return torch.randn(batch_size, n_dof, device="cuda", requires_grad=True)

    fast_torques = torch.cuda.make_graphed_callables(torques, (example(), example()))

    joints, velocities = example(), example()
    fast_torques(joints, velocities).square().mean().backward()
    print(joints.grad.shape)

The examples must have the same shapes, and the same ``requires_grad``, of the tensors used later.

Gradients Through a Simulation
------------------------------

.. warning::

    Do not use ``make_graphed_callables`` for a function called **several times** before ``backward()``, as the step of a simulation. Each call overwrites the values that the gradient of the previous ones needs, and the gradient is wrong **without any error**.

The solution is to record two graphs, one with the function and one that computes the function again together with its gradient. Only the inputs of each call need to be saved:

.. code-block:: python

    class Recorded:
        """A function and its gradient, recorded on the GPU and replayed without Python.

        The function takes and returns tuples of floating-point tensors.
        """

        def __init__(self, function, examples):
            def forward():
                with torch.no_grad():
                    return function(*self.inputs)

            def backward():
                with torch.enable_grad():
                    outputs = function(*self.variables)
                    return torch.autograd.grad(
                        outputs, self.variables, self.cotangents, materialize_grads=True
                    )

            self.inputs = [x.detach().clone() for x in examples]
            self.variables = [x.detach().clone().requires_grad_() for x in examples]
            self.cotangents = [torch.zeros_like(x) for x in forward()]
            self.forward, self.outputs = self.record(forward)
            self.backward, self.gradients = self.record(backward)

        @staticmethod
        def record(function):
            for _ in range(2):  # the first calls also initialize the GPU libraries
                function()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                outputs = function()
            return graph, outputs

        def __call__(self, *inputs):
            return Replay.apply(self, *inputs)


    class Replay(torch.autograd.Function):
        """Makes a recorded function visible to autograd."""

        @staticmethod
        def forward(ctx, recorded, *inputs):
            ctx.recorded = recorded
            ctx.save_for_backward(*inputs)
            for slot, x in zip(recorded.inputs, inputs):
                slot.copy_(x)
            recorded.forward.replay()
            return tuple(x.clone() for x in recorded.outputs)

        @staticmethod
        def backward(ctx, *cotangents):
            recorded = ctx.recorded
            with torch.no_grad():
                for slot, x in zip(recorded.variables, ctx.saved_tensors):
                    slot.copy_(x)
                for slot, x in zip(recorded.cotangents, cotangents):
                    slot.copy_(x)
            recorded.backward.replay()
            return (None, *(x.clone() for x in recorded.gradients))

The recorded function is then used as any other one. Here a robot with a fixed base is simulated for 20 steps, and the gradient of the final state goes back to the torques:

.. code-block:: python

    dt = 0.001

    def step(joints, velocities, torques):
        base_velocity = torch.zeros(batch_size, 6, device="cuda")
        M = kinDyn.mass_matrix(w_H_b, joints)[:, 6:, 6:]
        h = kinDyn.bias_force(w_H_b, joints, base_velocity, velocities)[:, 6:]
        factor, _ = torch.linalg.cholesky_ex(M)
        acceleration = torch.cholesky_solve((torques - h)[..., None], factor)[..., 0]
        velocities = velocities + dt * acceleration
        return joints + dt * velocities, velocities

    joints = 0.1 * torch.ones(batch_size, n_dof, device="cuda")
    velocities = torch.zeros(batch_size, n_dof, device="cuda")
    torques = torch.zeros(batch_size, n_dof, device="cuda", requires_grad=True)

    fast_step = Recorded(step, (joints, velocities, torques))

    for _ in range(20):
        joints, velocities = fast_step(joints, velocities, torques)
    joints.square().mean().backward()
    print(torques.grad.shape)

What Can Be Recorded
--------------------

All the methods of ``adam.pytorch.KinDynComputations`` can be recorded, also with their gradient. The rest of the function must follow some rules:

- **No values on the CPU.** ``print(x)``, ``x.item()``, ``x.cpu()`` or ``if x > 0`` stop the recording with an error. Use ``torch.where`` in place of ``if``.
- **No checks of the result.** ``torch.linalg.cholesky``, ``inv`` and ``solve`` check it on the CPU: use ``cholesky_ex``, ``inv_ex`` and ``solve_ex``. They do not raise an error if the matrix is singular: check the result outside of the graph.
- **Fixed shapes and types.** Record another graph for another size of the batch.
- **Fixed Python values.** Numbers, names of the frames, the velocity representation and the root link are those of the recording. After ``set_frame_velocity_representation`` or ``set_root_link`` record again.

Performance
-----------

Milliseconds for one call of the ``step`` above, with the 23 joints of iCub in single precision, on a laptop RTX 5090:

.. list-table::
   :header-rows: 1

   * - Batch
     - Without graphs
     - With graphs
     - Without graphs, with gradient
     - With graphs, with gradient
   * - 1
     - 25
     - 1.3
     - 104
     - 6.3
   * - 1024
     - 27
     - 2.1
     - 113
     - 8.3
   * - 4096
     - 27
     - 4.9
     - 118
     - 18.9

Without graphs the time does not depend on the size of the batch, because it is spent launching the operations. With graphs the computation itself starts to matter in the largest batches.

If PyTorch is not a requirement, consider the :doc:`JAX backend <../quickstart/jax>`: ``jax.jit`` also merges the small operations together, which a CUDA graph does not do, and it is much faster once compiled.

**See also:** :doc:`../quickstart/pytorch`, :doc:`backend_selection`, and the `documentation of PyTorch <https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-graphs>`_
