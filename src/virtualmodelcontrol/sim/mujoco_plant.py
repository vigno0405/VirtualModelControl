"""MujocoPlant: a robot and its contacts simulated by MuJoCo, read and commanded as the hardware.

MuJoCo is optional (``pip install virtualmodelcontrol[mujoco]``) and is imported when the first
plant is made.
"""

from __future__ import annotations

import contextlib
import math
import os
import xml.etree.ElementTree as ET
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from ..core.signals import Signals


def _mujoco() -> Any:
    try:
        import mujoco
    except ImportError:
        raise ImportError(
            "MujocoPlant needs MuJoCo: pip install virtualmodelcontrol[mujoco]"
        ) from None
    return mujoco


class MujocoPlant:
    """A robot in MuJoCo, for ``sim.run`` in place of a ``ModelPlant``.

    ``model`` is a URDF or an MJCF file (its path, or its text), an ``MjSpec`` or an ``MjModel``.
    ``joints`` names the joints that the controller sees, in the order of its q, hinges or slides;
    by default every hinge and slide of the model. The rest of the scene (a floor, a free object)
    moves on its own. ``motor_torque`` [N·m, or N on slides] acts on the joints directly, held
    between calls to ``advance``; the model's own actuators are off. MuJoCo's step is the one of the
    model, or ``max_step`` [s] when given, shortened to fit ``advance``.

    A URDF is read by ``MujocoPlant.scene``, without its meshes. The model and its state are
    ``model`` and ``data``, as MuJoCo has them.
    """

    def __init__(
        self,
        model: Any,
        joints: Sequence[str] | None = None,
        q0: ArrayLike | None = None,
        v0: ArrayLike | None = None,
        *,
        max_step: float | None = None,
    ) -> None:
        mujoco = _mujoco()
        if isinstance(model, (str, os.PathLike)):
            text = _text(model)
            if _is_urdf(text):
                model = self.scene(text)
            elif text is model:
                model = mujoco.MjModel.from_xml_string(text)
            else:  # from the file, so that it finds what it includes
                model = mujoco.MjModel.from_xml_path(str(model))
        if isinstance(model, mujoco.MjSpec):
            model = model.compile()
        self.model = model
        self.data = mujoco.MjData(model)
        one = (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
        every = {model.joint(i).name: model.joint(i) for i in range(model.njnt)}
        movable = [name for name, joint in every.items() if int(joint.type[0]) in one]
        self.joints = tuple(movable if joints is None else joints)
        unknown = [name for name in self.joints if name not in movable]
        if unknown or not self.joints:
            raise ValueError(f"no hinge or slide named {unknown}; the model has {movable}")
        self._q = np.array([every[name].qposadr[0] for name in self.joints])
        self._v = np.array([every[name].dofadr[0] for name in self.joints])
        self.model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_ACTUATION)
        self.max_step = float(model.opt.timestep if max_step is None else max_step)
        start = self.data.qpos[self._q] if q0 is None else q0
        self._q0 = np.array(start, dtype=float)
        self._v0 = np.zeros(len(self.joints)) if v0 is None else np.array(v0, dtype=float)
        self._viewer: Any = None
        self.reset()

    @staticmethod
    def scene(urdf: str | os.PathLike[str]) -> Any:
        """The ``MjSpec`` of a URDF (its path or its text), to add a floor, a table or an object to
        before it becomes a plant.

        Meshes are left out, so the links touch with their simple shapes only (spheres, cylinders,
        boxes), and the robot does not collide with itself. Joints that follow others (``mimic``)
        are refused: MuJoCo would let them move on their own.
        """
        mujoco = _mujoco()
        root = ET.fromstring(_text(urdf).encode())
        following = [j.get("name") for j in root.findall("joint") if j.find("mimic") is not None]
        if following:
            raise ValueError(
                f"the joints {following} follow others, which MuJoCo does not read from a URDF: "
                "hold them with robots.urdf.lock, or write the scene in MuJoCo's own format, with "
                "an <equality>"
            )
        for link in root.findall("link"):
            for shape in [*link.findall("visual"), *link.findall("collision")]:
                if shape.tag == "visual" or shape.find("geometry/mesh") is not None:
                    link.remove(shape)
            _straighten(link.find("inertial"))
        extension = root.find("mujoco")
        extension = ET.SubElement(root, "mujoco") if extension is None else extension
        compiler = extension.find("compiler")
        compiler = ET.SubElement(extension, "compiler") if compiler is None else compiler
        # MuJoCo 3 merges a chain of links on fixed joints with the wrong inertia (4 does it right)
        compiler.set("fusestatic", "false")
        spec = mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
        for geom in spec.geoms:
            geom.conaffinity = 0  # with contype 1: it touches the rest of the scene, not itself
        return spec

    @property
    def t(self) -> float:
        """Simulated time [s]."""
        return float(self.data.time)

    @property
    def q(self) -> np.ndarray:
        """The joints' positions [rad, or m]."""
        return np.array(self.data.qpos[self._q])

    @property
    def v(self) -> np.ndarray:
        """The joints' rates [rad/s, or m/s]."""
        return np.array(self.data.qvel[self._v])

    def reset(self, x0: Any = None, seed: int | None = None) -> None:
        """The whole scene back to its start and the joints to (q0, v0), or to ``x0 = (q, v)``; time
        0, zero command."""
        mujoco = _mujoco()
        q, v = (self._q0, self._v0) if x0 is None else x0
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self._q], self.data.qvel[self._v] = q, v
        self.u = np.zeros(len(self.joints))
        mujoco.mj_forward(self.model, self.data)

    def read(self) -> Signals:
        """The joints' positions and rates, as motor angles and rates and as q and v."""
        q, v = self.q, self.v
        return Signals(self.t, motor_position=q, motor_velocity=v, q=q, v=v)

    def write(self, cmd: Signals) -> None:
        """Hold ``motor_torque`` [N·m] until the next write."""
        u = np.array(cmd["motor_torque"], dtype=float)
        if u.shape != self.u.shape:
            raise ValueError(f"{len(self.joints)} joints, but {u.size} torques")
        self.u = u

    def advance(self, dt: float) -> None:
        """Simulate ``dt`` [s]."""
        mujoco = _mujoco()
        n = max(1, math.ceil(dt / self.max_step - 1e-9))
        self.model.opt.timestep = dt / n
        self.data.qfrc_applied[self._v] = self.u
        for _ in range(n):
            mujoco.mj_step(self.model, self.data)
        if self._viewer is not None and self._viewer.is_running():
            self._viewer.sync()

    @contextlib.contextmanager
    def viewer(self) -> Iterator[Any]:
        """MuJoCo's window, open during a ``with`` block; ``advance`` keeps it up to date."""
        import mujoco.viewer

        with mujoco.viewer.launch_passive(self.model, self.data) as window:
            self._viewer = window
            try:
                yield window
            finally:
                self._viewer = None

    def close(self) -> None:
        """Nothing to release."""


def _text(source: str | os.PathLike[str]) -> str:
    """The text of a file, or ``source`` itself when it is the text already."""
    if isinstance(source, str) and source.lstrip().startswith("<"):
        return source
    return Path(source).read_text(encoding="utf-8")


def _straighten(inertial: Any) -> None:
    """The inertia of a link about the axes of the link: MuJoCo 3 ignores that its frame is turned
    (4 does not)."""
    from scipy.spatial.transform import Rotation

    origin = None if inertial is None else inertial.find("origin")
    inertia = None if inertial is None else inertial.find("inertia")
    if origin is None or inertia is None or origin.get("rpy") is None:
        return
    R = Rotation.from_euler("xyz", [float(x) for x in origin.get("rpy").split()]).as_matrix()
    I = np.zeros((3, 3))  # noqa: E741
    entries = {"ixx": (0, 0), "ixy": (0, 1), "ixz": (0, 2), "iyy": (1, 1), "iyz": (1, 2)}
    entries["izz"] = (2, 2)
    for key, (i, j) in entries.items():
        I[i, j] = I[j, i] = float(inertia.get(key, 0.0))
    I = R @ I @ R.T  # noqa: E741
    for key, (i, j) in entries.items():
        inertia.set(key, repr(float(I[i, j])))
    origin.set("rpy", "0 0 0")


def _is_urdf(text: str) -> bool:
    try:
        return ET.fromstring(text.encode()).tag == "robot"
    except ET.ParseError as error:
        raise ValueError(f"this is neither a URDF nor an MJCF file: {error}") from None
