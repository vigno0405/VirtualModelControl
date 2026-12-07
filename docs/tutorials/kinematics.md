---
file_format: mystnb
kernelspec:
  name: python3
keywords: arm, orientation, tool, pose
---

# Kinematics and tool springs on the UR5

This tutorial works with a UR5. It computes where the tool is and how it moves when the joints move.
Then it shows what a virtual spring at the tool feels like from the joints. Finally it attaches a
spring to the orientation of the tool, and one that is stiff along some of the tool's axes and soft
along others.

The first half is useful for any robot. The second half is about controlling the orientation of a
tool, and it contains a mistake that is easy to make.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## The arm

The UR5 is described by its Denavit-Hartenberg table, and its flange is a site called `tool`. The
real arm only accepts positions for its six joints, not torques, so only its kinematics are used
here.

```{code-cell} python
:tags: [remove-input]
from schematics import ur5 as schematic
schematic.figure();
```

```{code-cell} python
:tags: [remove-input]
schematic.dh_table()
```

## Positions and rotations

`vmc.Kinematics` computes the position and the rotation of any site, for a given configuration. It
also computes their derivatives. These are exact, because they come from automatic differentiation.

```{code-cell} python
import numpy as np
import matplotlib.pyplot as plt
import virtualmodelcontrol as vmc
from virtualmodelcontrol import viz
from virtualmodelcontrol.robots import ur5

arm = ur5.arm()
kin = vmc.Kinematics(arm)
q = np.array([0.3, -1.1, 1.4, -1.6, -1.4, 0.2])  # [rad]
kin.position(q, "tool"), kin.rotation(q, "tool").round(3)
```

## Jacobians

The Jacobian $J$ says how fast the tool moves when the joints move, $\dot p = J \dot q$. The angular
Jacobian $J_\omega$ does the same for its angular velocity, $\omega = J_\omega \dot q$. Both are in
the base frame. To check them, move each joint a little and look at the difference:

```{code-cell} python
h, eye = 1e-6, np.eye(6)
J, Jw = kin.jacobian(q, "tool"), kin.angular_jacobian(q, "tool")
R = kin.rotation(q, "tool")
J_fd, Jw_fd = np.zeros((3, 6)), np.zeros((3, 6))
for i in range(6):
    up, down = q + h * eye[i], q - h * eye[i]
    dp = kin.position(up, "tool") - kin.position(down, "tool")
    J_fd[:, i] = dp / (2 * h)
    dR = (kin.rotation(up, "tool") - kin.rotation(down, "tool")) / (2 * h)
    W = dR @ R.T  # the skew matrix of the angular velocity
    Jw_fd[:, i] = [W[2, 1], W[0, 2], W[1, 0]]
print("J error:", np.abs(J - J_fd).max())
print("Jw error:", np.abs(Jw - Jw_fd).max())
```

## Hessians

The Jacobian itself changes when the robot moves. The Hessian $H_k = \partial^2 p_k / \partial q^2$
says how, and it predicts the position with one more term:

```{code-cell} python
H = kin.hessian(q, "tool")  # (3, 6, 6)
direction = np.ones(6) / np.sqrt(6)
steps = np.logspace(-4, -1, 13)  # [rad]
first, second = [], []
for s in steps:
    dq = s * direction
    exact = kin.position(q + dq, "tool")
    linear = kin.position(q, "tool") + J @ dq
    first.append(np.linalg.norm(exact - linear))
    second.append(np.linalg.norm(exact - linear - 0.5 * H @ dq @ dq))

fig, ax = plt.subplots()
ax.loglog(steps, first, "o-", label=r"$p + J\,\delta q$")
label = r"$+ \frac{1}{2}\,\delta q^\top H\,\delta q$"
ax.loglog(steps, second, "s-", label=label)
ax.set_xlabel(r"step $\|\delta q\|$ [rad]")
ax.set_ylabel("prediction error [m]")
ax.legend();
```

```{code-cell} python
:tags: [remove-cell]
from myst_nb import glue

slopes = [np.polyfit(np.log(steps), np.log(e), 1)[0] for e in (first, second)]
assert abs(slopes[0] - 2) < 0.1 and abs(slopes[1] - 3) < 0.1
glue("slope1", float(slopes[0]), display=False)
glue("slope2", float(slopes[1]), display=False)
```

As expected, the error of the first prediction decreases with the square of the step and the error
of the second with its cube. In the plot these are the slopes of the two lines, which are
{glue:text}`slope1:.1f` and {glue:text}`slope2:.1f`.

## The stiffness a tool spring gives the joints

Attach a spring of stiffness $K$ between the tool and a goal $g$. It pulls with $f = -K (p - g)$,
and the joints feel it as $\tau = J^\top f$. How stiff does a joint then feel when it is pushed?

The answer has two parts. The first is the one found in most textbooks, $J^\top K J$. The second
appears only when the spring is stretched, and comes from the Hessian: $-\sum_k f_k H_k$. A
comparison with a finite difference of the torque shows that both are needed:

```{code-cell} python
K = 500.0 * np.eye(3)  # [N/m]
goal = kin.position(q, "tool") + [0.05, 0.0, -0.03]  # [m]

def tool_torque(q):
    f = -K @ (kin.position(q, "tool") - goal)
    return kin.jacobian(q, "tool").T @ f

f = -K @ (kin.position(q, "tool") - goal)
geometric = J.T @ K @ J
stretched = -np.einsum("k,kij->ij", f, H)
fd = -np.column_stack(
    [(tool_torque(q + h * e) - tool_torque(q - h * e)) / (2 * h)
     for e in eye])
print("error with both terms:", np.abs(geometric + stretched - fd).max())
print("error without the Hessian term:", np.abs(geometric - fd).max())
```

## A spring on the tool's orientation

The orientation of the tool is a coordinate like any other, so a spring can act on it.
`OrientationError` is the rotation that takes the goal to the tool, written as a rotation vector
$\phi$ in the axes of the goal. A spring on it has a stiffness $K_r$ in N·m/rad and stores the
energy $\tfrac12 \phi^\top K_r \phi$.

The joints feel the torque $-(\partial\phi/\partial q)^\top K_r \phi$. It is tempting to use the
angular Jacobian $J_\omega$ in place of $\partial\phi/\partial q$, but the two are the same only
near the goal. The library computes the exact derivative, so the torque is correct at any distance.

To check it, take a goal that is 0.8 rad away from the tool. If the torque is correct, it must be
minus the gradient of the energy. The compiled functions, called directly, return both. `law.tau`
and `law.energy` take the configuration, the velocity, the virtual state of the controller (here
there is none), the live values and the time. `vmc.math.exp_so3` turns a rotation vector into a
matrix, and `log_so3` does the opposite.

```{code-cell} python
Kr = np.diag([30.0, 20.0, 10.0])  # [N·m/rad], in the goal's axes
axis = np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8])
none = np.zeros(0)

def spring(angle):
    """The compiled spring, and the goal orientation ``angle`` away."""
    R_goal = R @ vmc.math.exp_so3(angle * axis).T
    error = vmc.OrientationError(arm.model, "tool",
                                 goal=vmc.math.log_so3(R_goal))
    ctrl = vmc.Mechanism("ctrl")
    ctrl.add("turn", vmc.LinearSpring(error, Kr))
    return vmc.compile(vmc.VirtualMechanismSystem(arm, ctrl)), R_goal

def torque(law, q):
    return np.array(law.tau(q, 0 * q, none, law.live_values(), 0.0)).ravel()

def energy(law, q):
    return float(law.energy(q, 0 * q, none, law.live_values(), 0.0)[0])

law, R_goal = spring(0.8)
rise = [energy(law, q + h * e) - energy(law, q - h * e) for e in eye]
gradient = np.array(rise) / (2 * h)
print("torque + gradient of the energy:",
      np.abs(torque(law, q) + gradient).max())
```

And how wrong would it be to use $J_\omega$? The torque would be
$-(R_\text{goal}^\top J_\omega)^\top K_r \phi$. The next plot compares it with the exact one while
the goal moves away:

```{code-cell} python
angles = np.linspace(0.05, 2.2, 12)  # [rad]
share = []
for angle in angles:
    law, R_goal = spring(angle)
    phi = vmc.math.log_so3(R_goal.T @ R)
    naive = -(R_goal.T @ Jw).T @ Kr @ phi
    exact = torque(law, q)
    share.append(np.abs(naive - exact).max() / np.abs(exact).max())

fig, ax = plt.subplots()
ax.plot(angles, 100 * np.array(share), "o-")
ax.set_xlabel("angle from the goal [rad]")
ax.set_ylabel(r"error of the $J_\omega$ torque [%]");
```

```{code-cell} python
:tags: [remove-cell]
from myst_nb import glue

assert share[0] < 0.03 and share[-1] > 0.3
glue("naive_far", float(100 * share[7]), display=False)
glue("naive_angle", float(angles[7]), display=False)
```

Near the goal there is no difference, but at {glue:text}`naive_angle:.1f` rad the error is
{glue:text}`naive_far:.0f` %.

A damper can act on the same coordinate. It acts on the speed at which the error changes, which near
the goal is the angular velocity of the tool relative to the goal.

## A spring along the tool's axes

Often the stiffness has to be defined in the axes of the tool. To insert a peg, for example, the
tool should be stiff in one direction and soft in another, however it is turned.
`vmc.InFrame(c, model, site)` takes a vector $c$ and expresses it in the axes of a frame,
$R^\top c$. `vmc.FromFrame` does the opposite.

A spring $K$ on `InFrame(tool - goal, ...)` has the stiffness $R K R^\top$ in the base frame, so it
turns together with the tool. When the tool is at the goal, the joints feel $J^\top R K R^\top J$,
as a finite difference confirms:

```{code-cell} python
Kt = np.diag([400.0, 40.0, 400.0])  # [N/m] along the tool's x, y and z
goal = kin.position(q, "tool")  # the tool is on its goal
ctrl = vmc.Mechanism("ctrl")
along = vmc.InFrame(arm.point("tool") - goal, arm.model, "tool")
ctrl.add("hold", vmc.LinearSpring(along, Kt))
law = vmc.compile(vmc.VirtualMechanismSystem(arm, ctrl))
pushes = [torque(law, q + h * e) - torque(law, q - h * e) for e in eye]
fd = -np.column_stack(pushes) / (2 * h)
print("error:", np.abs(J.T @ R @ Kt @ R.T @ J - fd).max())
```

## Moving the joints

To finish, a video. `viz.animate` needs only the times and the configurations, so it can show any
motion, even one that wasn't simulated. Here three joints move smoothly back and forth:

```{code-cell} python
:tags: [remove-output]
t = np.linspace(0.0, 4.0, 401)  # [s]
sweep = np.outer(np.sin(np.pi * t / 2), [0.5, 0.4, -0.5, 0.0, 0.0, 0.0])
log = {"t": t[:, None], "q": q + sweep}
viz.animate(arm, log, "kinematics.mp4", plane="xz", trace="tool")
```

```{video} kinematics.mp4
:caption: A joint sweep of the UR5 replayed from its kinematics, with the path of the tool.
```
