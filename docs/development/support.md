---
keywords: versions, deprecation
---

# Support policy

This page is for projects that depend on the library. It lists the supported versions of Python,
what may change between two releases, and what is not guaranteed.

## Versions of Python and of the packages

The library works with Python 3.10 to 3.14, and with numpy 1.26 or any 2.x. The tests run after
every push, in these combinations:

| System | Python | numpy |
|---|---|---|
| Ubuntu 22.04 | 3.10 | 1.26 and 2.x |
| Ubuntu 24.04 | 3.12 | 1.26 and 2.x |
| Ubuntu 24.04 | 3.14 | 2.x |

Another job uses Python 3.10 with the oldest supported packages, which are numpy 1.26, SciPy 1.11,
CasADi 3.6 and matplotlib 3.8. The tests have also been run from a fresh clone with Python 3.11 and
3.13. The optional packages have their own jobs. PyTorch, for the exported models and the trainings,
is tested with its newest release. MuJoCo is tested with 3.9, the last version for Python 3.10, and
with its newest release. scaly is tested on Python 3.12 with its newest 0.1 release.

When a version of Python reaches the end of its life, the next minor release stops supporting it,
and the [changelog](changelog.md) says so. The same is true for old versions of numpy, SciPy, CasADi
and matplotlib.

On macOS and Windows the tests don't run after every push, but before a release.

## Versions of the library

The library follows [semantic versioning](https://semver.org). If only the second or the third
number of the version changes, existing code continues to work. Before something is removed, it
gives a `DeprecationWarning` for at least one minor release, and it disappears only in a major one.

This is true for everything in the [reference](../api/index.md), which lists the names in the
`__all__` of each module. Names that start with an underscore, and modules that are not in the
reference, are internal and can change at any time.

:::{important}
When a mistake is fixed, the numbers can change. The changelog then says what changed and from which
version, as it did in 0.2.0 for the efficiency of the tendons. If an experiment always has to give
the same result, pin the version, as explained in [Installation](../installation.md).
:::

The logs contain the version of the library and the version of their own format. New versions of the
library can read old logs. If a log is newer than the library, a message asks for an update. Changes
to the format of the configuration files are listed in the changelog.

## Safety

:::{warning}
The library can't guarantee that a real robot is safe. It doesn't limit the torques without the
output stage that does it. The [safety filter](../tutorials/safety.md) knows only its model of the
robot, and is not a certified safety function. And a controller that is passive in theory can still
become unstable, because of the delay and the sampling of the control loop. Before the first use on
a robot, read "Before the first run" in [Real-time runs](../tutorials/real-time.md).
:::

## Problems

Bugs, and pages that don't work as they say, can be reported on the [issue
tracker](https://github.com/CREATE-Lab-EPFL/VirtualModelControl/issues). A report should include the
output of `pip show virtualmodelcontrol` and of
`python -c "import casadi, numpy; print(casadi.__version__, numpy.__version__)"`.
