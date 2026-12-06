"""The data of the grasp explorer (grasp-explorer.md) and of the taxonomy's board
(grasp-taxonomy.md), computed by the library at an HTML build.

The data take about a minute to compute, so they are kept with the doctrees and computed again
only when the library's sources or ``scripts/grasp_explorer_data.py`` change. The 3D viewer is
the package's own ``viz/scene.js``, copied beside them as ``vmc-scene.js``.
"""

from __future__ import annotations

import hashlib
import importlib.util
import shutil
from pathlib import Path

from sphinx.application import Sphinx
from sphinx.util import logging

import virtualmodelcontrol

logger = logging.getLogger(__name__)
SCRIPT = Path(__file__).parent.parent / "scripts" / "grasp_explorer_data.py"
PACKAGE = Path(virtualmodelcontrol.__file__).parent


def _digest() -> str:
    """A hash of the library's sources and of the script that computes the data."""
    h = hashlib.sha256()
    for path in sorted(PACKAGE.rglob("*")):
        if path.suffix in {".py", ".yaml", ".js"}:
            h.update(path.relative_to(PACKAGE).as_posix().encode())
            h.update(path.read_bytes())
    h.update(SCRIPT.read_bytes())
    return h.hexdigest()


def _write(app: Sphinx) -> None:
    if app.builder.format != "html":
        return
    out = Path(app.doctreedir) / "grasp-explorer"  # every file in it is published
    out.mkdir(parents=True, exist_ok=True)
    stamp, digest = out.with_suffix(".digest"), _digest()
    if not (stamp.is_file() and stamp.read_text() == digest):
        logger.info("grasp explorer: computing its data with the library (about a minute)")
        spec = importlib.util.spec_from_file_location("grasp_explorer_data", SCRIPT)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.write(out)
        stamp.write_text(digest)
    shutil.copyfile(PACKAGE / "viz" / "scene.js", out / "vmc-scene.js")
    app.config.html_static_path.append(str(out))


def setup(app: Sphinx) -> dict[str, bool]:
    app.connect("builder-inited", _write)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
