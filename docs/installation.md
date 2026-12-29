---
keywords: pip, conda, ROS, update, upgrade, Windows, macOS, Linux
---

# Installation

The library runs on Linux, macOS and Windows, and needs Python 3.10 or newer. There is nothing to
compile, because pip installs it together with everything it uses.

## With pip

In an existing Python environment, one command is enough:

```bash
pip install virtualmodelcontrol
```

Then check that it works. This should print the version that was installed:

```bash
python -c "import virtualmodelcontrol as vmc; print(vmc.__version__)"
```

If pip stops with `error: externally-managed-environment`, it belongs to the Python of the system,
which recent versions of Ubuntu and Debian protect. Create an environment as explained below, and
install the library there.

## In a virtual environment

A virtual environment is a folder with its own Python packages, separate from the rest of the
system. On Linux and macOS it is created like this:

```bash
python3 -m venv ~/venvs/vmc
~/venvs/vmc/bin/pip install virtualmodelcontrol
~/venvs/vmc/bin/python -c "import virtualmodelcontrol as vmc; print(vmc.__version__)"
```

On Ubuntu the first line may fail because the `python3-venv` package is missing. Install it once,
and try again:

```bash
sudo apt install python3-venv
```

On Windows, use PowerShell:

```powershell
py -m venv $HOME\venvs\vmc
& $HOME\venvs\vmc\Scripts\pip install virtualmodelcontrol
& $HOME\venvs\vmc\Scripts\python -c "import virtualmodelcontrol as vmc; print(vmc.__version__)"
```

## With conda

With conda, let conda install Python, and let pip install the library:

```bash
conda create -n vmc -c conda-forge --override-channels python=3.12 -y
conda activate vmc
pip install virtualmodelcontrol
python -c "import virtualmodelcontrol as vmc; print(vmc.__version__)"
```

The conda-forge channel is used because the default channels of a new conda installation first
require accepting Anaconda's terms of service, and otherwise stop with
`CondaToSNonInteractiveError`.

## With ROS 2 in the same shell

The library doesn't need ROS. But if the terminal loads ROS 2, for example from `.bashrc`, the
variable `PYTHONPATH` points to ROS's own Python packages, and this causes two problems. Python may
import ROS's version of a package instead of the one in the environment. And pip may print an error
about unrelated packages, such as `generate-parameter-library-py requires jinja2`, even though the
library was installed correctly.

To avoid both, clear `PYTHONPATH` when installing or running the library:

```bash
env -u PYTHONPATH ~/venvs/vmc/bin/pip install virtualmodelcontrol
env -u PYTHONPATH ~/venvs/vmc/bin/python -c "import virtualmodelcontrol as vmc; print(vmc.__version__)"
```

With conda this can be done once for the whole environment, before activating it for the first time:

```bash
conda create -n vmc -c conda-forge --override-channels python=3.12 -y
conda env config vars set PYTHONPATH= -n vmc
conda activate vmc
pip install virtualmodelcontrol
```

From then on, conda prints a warning about overwriting `PYTHONPATH` when the environment is
activated. This is intended, and ROS's value comes back when the environment is deactivated.

## The development version

The newest code is on the `main` branch on GitHub, and can be installed directly:

```bash
pip install --upgrade "git+https://github.com/CREATE-Lab-EPFL/VirtualModelControl.git"
```

This documentation always describes that version. When `main` contains something that has not been
released yet, it is listed in the [changelog](development/changelog.md) under "Unreleased".

## Update

The library doesn't update by itself. For an installation from PyPI, this gets the latest release:

```bash
pip install --upgrade virtualmodelcontrol
```

For an installation from GitHub, repeat the command of the previous section. pip reinstalls the
library only if `main` has changed.

For a clone installed with `pip install -e .`, pull the new code. The second command is needed only
when the dependencies have changed, but it does no harm:

```bash
cd VirtualModelControl
git pull
pip install -e .
```

## A fixed version

In an experiment, the code should stay the same from one day to the next. Install an exact version,
and change it only on purpose:

```bash
pip install "virtualmodelcontrol==3.6.1"
```

In a `requirements.txt` file, write `virtualmodelcontrol==3.6.1`. In a conda `environment.yml`, list
the same line under `pip:`. `pip show virtualmodelcontrol` prints the installed version. The
[changelog](development/changelog.md) says what changed between one version and the next.

## What pip installs

None of these has to be installed by hand. The list is useful when the library is combined with
other packages:

| Package | Version | What it is used for |
| --- | --- | --- |
| [numpy](https://numpy.org) | 1.26 or newer, including 2.x | Arrays |
| [CasADi](https://web.casadi.org) | 3.6 or newer | The models, their derivatives and the compiled controllers |
| [SciPy](https://scipy.org) | 1.11 or newer | Rotations, and fitting parameters and grasps |
| [matplotlib](https://matplotlib.org) | 3.8 or newer | Figures and animations |
| [imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg) | 0.5 or newer | MP4 videos |
| [PyYAML](https://pyyaml.org) | 6 or newer | Configuration files |

Three more packages are optional, and each one is needed only for one thing.

[MuJoCo](https://mujoco.org) 3.3 or newer is needed to [simulate in MuJoCo](tutorials/mujoco.md), and
is installed with `pip install virtualmodelcontrol[mujoco]`.

[PyTorch](https://pytorch.org) 2.0 or newer is needed to [train
networks](tutorials/learn-dynamics.md) and to [export a model as PyTorch
code](tutorials/outside.md). It is installed with `pip install virtualmodelcontrol[torch]`. On Linux
this downloads several gigabytes for the graphics card, which the library doesn't use. To avoid
them, first run `pip install torch --index-url https://download.pytorch.org/whl/cpu`.

[scaly](https://github.com/PREDICT-EPFL/scaly) 0.1 is needed to [rebuild a
model in scaly](tutorials/outside.md#scaly) and write it as C, and is installed with
`pip install virtualmodelcontrol[scaly]`. It needs Python 3.12 or newer and a C compiler. On an
older Python the extra installs nothing.

## Uninstall

```bash
pip uninstall virtualmodelcontrol
```

## Run the examples

Every tutorial and example is a sequence of pieces of code to run in order. They can be copied into
a Jupyter notebook, into IPython, or one after the other into a script. Use the Python of the
environment where the library is installed, which for the virtual environment above is
`~/venvs/vmc/bin/python`.

In a notebook or in IPython, the value of the last line is shown automatically. In a script, use
`print(...)` for a value, and `plt.show()` or `plt.savefig("figure.png")` for a plot. Videos are
saved in the current folder.

Sometimes the text mentions a number, such as a distance or a time, that doesn't appear in the code.
These numbers are computed from the same variables in hidden pieces of code, so they can always be
computed again and compared.

If something goes wrong, have a look at [Troubleshooting](troubleshooting.md).
