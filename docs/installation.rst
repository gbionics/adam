Installation
============

adam requires Python 3.11 or later. Install it using your preferred package manager.

Quickstart
----------

Install with your preferred backend(s):

.. code-block:: bash

    # Single backend
    pip install adam-robotics[jax]        # JAX backend
    pip install adam-robotics[casadi]     # CasADi backend
    pip install adam-robotics[pytorch]    # PyTorch backend

    # Optional model interfaces
    pip install adam-robotics[mujoco]     # MuJoCo model loading
    pip install adam-robotics[usd]        # OpenUSD model loading/conversion
    pip install adam-robotics[visualization]  # viser-based visualization

    # All backends
    pip install adam-robotics[all]        # jax + casadi + pytorch + viser

Or with conda:

.. code-block:: bash

    conda install -c conda-forge adam-robotics-casadi
    conda install -c conda-forge adam-robotics-jax
    conda install -c conda-forge adam-robotics-pytorch
    conda install -c conda-forge mujoco
    conda install -c conda-forge openusd

Which Backend?
--------------

See the :doc:`guides/backend_selection` guide to choose the right backend for your use case.

Development Install
--------------------

The development environments are managed with `pixi <https://pixi.sh>`_ and defined in ``pixi.toml``. Clone the repository and run the tests:

.. code-block:: bash

    git clone https://github.com/ami-iit/adam.git
    cd adam
    pixi run test

This installs adam in editable mode, with all the backends, the model interfaces, and the testing tools. The available environments are:

- ``default``: dependencies from conda-forge, on Linux, macOS (Apple silicon), and Windows (without JAX and PyTorch). On Linux with an NVIDIA GPU, JAX and PyTorch are installed with CUDA.
- ``pypi-py311`` and ``pypi-py312``: dependencies from PyPI, on Linux.
- ``docs``: tools to build the documentation, on Linux.
- ``lint``: tools to format the code.

.. code-block:: bash

    pixi shell                      # Activate the default environment
    pixi run test -n 4              # Run the tests in 4 parallel processes
    pixi run -e pypi-py312 test     # Test with the dependencies from PyPI
    pixi run docs                   # Build the documentation in docs/_build
    pixi run format                 # Format the code

The versions of the dependencies are locked in ``pixi.lock``. After changing the dependencies in ``pixi.toml`` or ``pyproject.toml``, run ``pixi lock`` and commit the file. Use ``pixi update`` to update them to their latest versions.

You can also install adam in editable mode with pip:

.. code-block:: bash

    pip install -e .[test]

GPU Support (JAX & PyTorch)
---------------------------

**JAX with GPU**

Follow the `JAX GPU installation guide <https://jax.readthedocs.io/en/latest/installation.html>`_ for GPU support.

**PyTorch with GPU**

PyTorch is automatically GPU-compatible. Check also `PyTorch installation guide <https://pytorch.org/get-started/locally/>`_.
