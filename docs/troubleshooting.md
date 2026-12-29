---
file_format: mystnb
kernelspec:
  name: python3
keywords: errors, problems, help, crash, slow, ROS
---

# Troubleshooting

Here are the problems that people meet most often, and how to solve them. Other problems can be
reported [as an issue](https://github.com/CREATE-Lab-EPFL/VirtualModelControl/issues), with the code
that was run and its output.

## Import errors with ROS 2 sourced

If an import fails in a terminal where ROS 2 is loaded, Python is probably taking numpy, matplotlib
or another package from ROS instead of the environment. This happens because ROS sets the variable
`PYTHONPATH`. Clear it when installing or running the library:

```bash
env -u PYTHONPATH ~/venvs/vmc/bin/python -c "import virtualmodelcontrol"
```

With conda this can be [done once for the whole
environment](installation.md#with-ros-2-in-the-same-shell).

## No virtual environment on Ubuntu

If `python3 -m venv` fails with "ensurepip is not available", the `python3-venv` package is missing.
Install it and try again:

```bash
sudo apt install python3-venv
```

## CasADi does not import

CasADi normally comes ready to use. If pip starts to build it from source, or if `import casadi`
fails, there is no ready version for this Python or this platform. The easiest solution is to create
an environment with another version of Python. To see which ones are available, look at the names of
the files on CasADi's [PyPI page](https://pypi.org/project/casadi/), where `cp312` means Python
3.12.

## Compiling takes long

For the robots in this library, compiling a controller takes a fraction of a second, and a control
step takes 20 to 40 µs. A larger model needs more time to compile.

If a program seems slow, check that it doesn't compile more often than necessary. To change a
stiffness or a goal while the robot runs, use `controller.set`, which doesn't compile anything. A
new `compile` is needed only after a change of the geometry, of a mass or of the point where an
element is attached. [Parameters](tutorials/parameters.md) explains the difference.

## Figures and LaTeX

`viz.use_style()` writes the text of the figures with LaTeX if it finds `latex` and `dvipng`. If it
then stops because a LaTeX package is missing, install what matplotlib needs:

```bash
sudo apt install texlive-latex-extra texlive-fonts-recommended cm-super dvipng
```

The other solution is to do without LaTeX. The figures look almost the same:

```{code-cell} python
from virtualmodelcontrol import viz

viz.use_style(usetex=False)
```

There is also a problem in matplotlib 3.11, which loses the minus signs when it saves a PDF with
LaTeX. Until it is fixed, use matplotlib 3.10 for those figures.

## Saving videos

To save an MP4, `viz.animate` uses the ffmpeg that pip installs with `imageio-ffmpeg`. On a few
platforms this package doesn't include ffmpeg. In that case install ffmpeg with the package manager,
or save the video as `.gif` or `.webp`.
