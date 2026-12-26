---
keywords: develop, tests, style
---

# Contributing

This page explains how to set up a copy of the repository, how to check a change, and which rules
the code, the tests and the documentation follow.

## Set up

Clone the repository, and then create an environment inside it. On Linux or macOS:

```bash
cd VirtualModelControl
python3 -m venv .venv
.venv/bin/pip install -e ".[dev,docs]"
```

:::{tip}
If ROS 2 is sourced in the terminal, put `env -u PYTHONPATH` in front of every command on this page.
Otherwise Python may load the packages of ROS instead of those in the environment.
:::

## Check a change

Run these checks before sending a change. They are the same that run on GitHub, and all of them have
to pass:

```bash
cd VirtualModelControl
.venv/bin/python -m pytest
.venv/bin/ruff check . && .venv/bin/ruff format --check .
.venv/bin/mypy
.venv/bin/lint-imports
.venv/bin/sphinx-build -W -b html docs docs/_build/html
```

The last command builds this website, at `docs/_build/html/index.html`. The extra `docs` also
installs PyTorch and MuJoCo, which some pages and some tests need. Without them, those tests are
skipped. The same goes for scaly, installed with `pip install -e ".[scaly]"` on Python 3.12 or
newer.

On Linux, pip installs PyTorch with several gigabytes for the graphics card. For a smaller download,
first install the version without them:

```bash
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Code

- **Use SI units** inside the library. Degrees are allowed only in the hardware profiles.
- **Don't write numbers in the code of a model.** Every dimension and every physical quantity is a
  `Param`, with its default value in the template of the robot. The templates accept the dimensions
  as arguments.
- **Write each model once**, with CasADi. The numpy, PyTorch and scaly versions are generated from
  it (`core.backends`, `core.scaly_backend`), so please don't add a second copy.
- **Keep the docstrings short**, from one to three lines in the numpydoc style, with the units of
  physical quantities. The theory belongs in the documentation.
- **New behavior is optional.** People pin a version for their experiments, and a finished
  experiment has to give the same result after an update.
- **Respect the layers.** Each subpackage has to work without the ones above it. `lint-imports`
  checks this.
- **Stay out of the communication.** The library turns measurements into commands. How they reach
  the robot is decided outside.
- **Never run anything on a real robot** without the permission of its owner.
- **Add a line to `CHANGELOG.md`**, under "Unreleased", for every change.

## Tests

The folder `tests/` has the same structure as `src/`. Derivatives are checked against finite
differences, and energies against the balance of power. Code that comes from an earlier
implementation is compared with the results recorded there, which are the small `.npz` files in
`tests/data/`.

The documentation is tested too. `tests/test_readme.py` runs the examples of the README, and
`tests/test_docs.py` checks some of the rules below. There are also benchmarks, which run only on
request:

```bash
cd VirtualModelControl
.venv/bin/python -m pytest -m bench
```

## Documentation

The pages are notebooks written in MyST Markdown. Their code runs every time the website is built,
and if there is an error the build fails. So the pages always work with the current version.

A page should read like an explanation to a new colleague, in an impersonal style:

- **Start with the question.** The first sentences say what the page does and why it is interesting.
  The details come later.
- **Write full sentences, in simple words**, and explain one idea at a time. Avoid "we" and "you":
  steps are in the imperative, and the other sentences are about the library, the robot or the
  figure.
- **Show, then explain.** In a tutorial, each step has a heading, a few sentences, the code and the
  result. After a figure, say what it shows and whether this is the expected result.
- **Say each thing once**, and link to it from the other pages. At the end, suggest what to read
  next.

There are also some technical rules:

- Add a new tutorial to `docs/index.md`, in the tab of its topic (Build, Run, Force and energy,
  Planning, Grasp or Learning).
- Write `keywords` at the top of the page, with the words that somebody might search for and that
  are not in the title. The search treats them like the title.
- Visible lines of code have at most 76 characters.
- The numbers in the text are computed by the page itself and inserted with `glue`.
- Figures use `vmc.viz`, in the style set by `docs/docs_setup.py`. The drawings of the robots are
  made from their Params by the modules in `docs/schematics/`.
- If a page simulates something, show it with `viz.animate` and the `video` directive.

## Releases

The library follows semantic versioning, and the version is taken from the git tag. To make a
release:

1. In `CHANGELOG.md`, replace "Unreleased" with the new version and the date, and add the link that
   compares it with the previous version at the end of the file. Write the same version and date in
   `CITATION.cff`, and the new version in the example of `docs/installation.md`.
2. Push `main`, and wait until all the checks have passed.
3. Create the tag and push it:
   ```bash
   cd VirtualModelControl
   git tag -a vX.Y.Z -m "virtualmodelcontrol X.Y.Z"
   git push origin vX.Y.Z
   ```

GitHub then builds the package, publishes it on PyPI and creates the release. The website is updated
separately, every time a push to `main` changes the code or the documentation.
