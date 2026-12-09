"""Contact force from the controller's command and the robot's own model."""

from __future__ import annotations

from typing import Any

import casadi as ca
import numpy as np
from numpy.typing import ArrayLike

from ..control.state import require_motor_layout
from ..models.kinematics import Kinematics, contact_map
from .balance import balance


class ContactForce:
    """The force [N] the robot exerts at ``site`` when it rests, from what its controller commands.

    What the controller's law delivers and the robot's own stiffness and weight (``robot``: the
    model of those, without the surroundings) do not balance goes through the contact; with a
    ``normal`` it is the force along it. The normal is in the base frame, or with
    ``frame="site"`` in the site's own frame, so that it turns with the site (a fingertip's pad,
    say, as a hand map's ``Site.normal``). Velocities and output stages are left out.
    """

    def __init__(
        self,
        controller: Any,
        site: Any,
        normal: ArrayLike | None = None,
        robot: Any = None,
        *,
        frame: str = "base",
    ) -> None:
        if frame not in ("base", "site"):
            raise ValueError(f"the normal's frame is 'base' or 'site', not {frame!r}")
        require_motor_layout(controller, "ContactForce")
        x, theta, held = balance(controller, robot)
        robot_model = controller.compiled.system.robot
        _, R, J = Kinematics(robot_model, coordinates="motors").functions(site)(theta)[:3]
        self._terms = ca.Function("terms", [x], [held, J, R])
        self._normal = None if normal is None else np.asarray(normal, dtype=float)
        self.frame = frame

    def __call__(self, controller: Any) -> np.ndarray:
        """The force at the controller's last step, (3,)."""
        held, J, R = (np.array(m) for m in self._terms(controller.inputs()))
        normal = self._normal
        if normal is not None and self.frame == "site":
            normal = R @ normal
        return contact_map(J, normal) @ held.ravel()
