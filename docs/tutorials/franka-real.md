---
file_format: mystnb
kernelspec:
  name: python3
keywords: >-
  FR3, Franka Research 3, ROS 2, franka_ros2, ros2_control, libfranka, hardware, torque control
---

# Run on the real Franka

This page connects a controller of the library to a real Franka FR3 through ROS 2 and
[franka_ros2](https://github.com/frankarobotics/franka_ros2). It describes what is different from
the simulation, and gives a small ROS 2 package to start from.

:::{warning}
**The code of this page has not been tested on the real arm yet.** It was compiled for ROS 2 Humble
and tested with simulated hardware. Read [Before the first run](#before-the-first-run), start with
the small forces used here, and keep the stop button in your hand.
:::

```{code-cell} python
:tags: [remove-cell]
import docs_setup
from myst_nb import glue
```

## What is different from the simulation

- **The weight.** The arm compensates its own weight and the friction of its joints. The commanded
  torques are added to them. So the robot is `franka.arm(gravity=None)`, and the controller has no
  `GravityCompensation`. If the arm carries a hand or a tool, enter its mass in Desk, the web page
  of the robot.
- **The rate.** The arm wants a new torque every millisecond. If it changes faster than 1000 N·m/s,
  the arm stops with an error.
- **The connection.** The library doesn't know ROS. The torques are computed by a Python node, and a
  Python program can be late. So the torques don't go directly to the arm. They pass through a small
  controller in C++, called the relay, which runs in the 1 kHz loop.

```text
              positions, speeds (1 kHz)
   arm  ------------------------------------>  vmc_node.py
    ^                                              |
    |        ros2_control        a ROS 2 topic     |
    +---------  relay  <---------------------------+
          limits, brakes           torques
```

## The controller

The controller is in its own file, without ROS, so it can be tried in simulation before:

```{literalinclude} franka_ros2/scripts/vmc_controller.py
:language: python
:lines: 3-
```

The spring pulls with at most 10 N, so a person can always hold the arm back. Two repulsors have a
strength of zero until they are needed, one for the table and one for the ends of the joints. The
[safety filter](safety.md) raises them to keep the flange 15 cm above the base and the joints away
from their ends. It also lowers the force of the spring, down to zero, to keep the speeds below a
fifth of the maximum. Change the height if the table is somewhere else.

This is a run in simulation. The goal is below the limit on purpose:

```{code-cell} python
import sys

import numpy as np
import matplotlib.pyplot as plt
import virtualmodelcontrol as vmc
from virtualmodelcontrol.robots import franka

sys.path.insert(0, "franka_ros2/scripts")
from vmc_controller import ARM, make_controller

controller = make_controller()
controller.set({"ctrl.reach.goal": [0.45, 0.10, 0.05]})  # [m]
plant = vmc.sim.ModelPlant(ARM, q0=franka.HOME)
log = vmc.sim.run(plant, controller, vmc.sim.SimClock(0.001), T=6.0)
rows, kin = log.arrays(), vmc.Kinematics(ARM)
height = [kin.position(q, "flange")[2] for q in rows["q"]]
fig, ax = plt.subplots()
ax.plot(rows["t"], height)
ax.axhline(0.15, color="k", ls="--", lw=2)
ax.set_xlabel("time [s]")
ax.set_ylabel("height of the flange [m]");
```

```{code-cell} python
:tags: [remove-cell]
top = 0.2 * ARM.params["limits.velocity"].value
assert min(height) > 0.1499 and (np.abs(rows["v"]) < 1.01 * top).all()
glue("torque", float(np.abs(rows["motor_torque"]).max()), display=False)
```

The arm goes down slowly and stops at the limit. The torques never exceed {glue:text}`torque:.0f`
N·m. Always make this test with the controller that will run on the arm.

## The relay

The relay receives the torques and sends them to the arm, with three protections:

- it limits each torque,
- it limits how fast they change, below what the arm accepts,
- if no new torque arrives for 20 ms, it brakes the arm with a damper on each joint. This happens,
  for example, when the Python node is stopped.

This is the function that runs every millisecond. The whole file is
[torque_relay.cpp](https://github.com/CREATE-Lab-EPFL/VirtualModelControl/blob/main/docs/tutorials/franka_ros2/src/torque_relay.cpp):

```{literalinclude} franka_ros2/src/torque_relay.cpp
:language: cpp
:start-at: "controller_interface::return_type update"
:end-before: " private:"
```

Its numbers are in a file of parameters:

```{literalinclude} franka_ros2/config/torque_relay.yaml
:language: yaml
```

## The node

The node reads the joints, calls the controller and publishes the torques. At the beginning, the
goal is the point where the flange is, so the arm stays still until a new goal arrives:

```{literalinclude} franka_ros2/scripts/vmc_node.py
:language: python
:pyobject: VMCNode
```

## Install

This needs a computer where [franka_ros2](https://github.com/frankarobotics/franka_ros2) works, with
its examples already tried on the arm. The package of this page goes into the same workspace, here
`~/franka_ros2_ws`:

```bash
git clone --depth 1 https://github.com/CREATE-Lab-EPFL/VirtualModelControl.git ~/VirtualModelControl
cp -r ~/VirtualModelControl/docs/tutorials/franka_ros2 ~/franka_ros2_ws/src/vmc_franka
cd ~/franka_ros2_ws
source install/setup.bash
colcon build --packages-select vmc_franka
```

The library has to be installed for the Python of ROS. The packages of ROS 2 Humble were built for
the first version of numpy:

```bash
/usr/bin/python3 -m pip install --user virtualmodelcontrol "numpy<2"
```

## Before the first run

- Try the controller in simulation, with the same goals.
- In Desk, check the end effector, and start with an empty workspace.
- Keep the stop button in your hand, and nobody within reach of the arm.
- Look at the torques before using them, as in the second step below.
- Start with weak springs. Make them stiffer in small steps, and change one thing at a time.

## Run

Each step needs its own terminal, with `source ~/franka_ros2_ws/install/setup.bash` before. The
first one starts the driver, with the address of the arm:

```bash
ros2 launch franka_bringup franka.launch.py arm_id:=fr3 robot_ip:=172.16.0.3
```

The second one starts the node. The arm doesn't receive anything yet, because the relay is not
there. In a third terminal, look at the torques and at their rate. With the arm still, they should
be close to zero, and the rate close to 1000:

```bash
ros2 run vmc_franka vmc_node.py
```

```bash
ros2 topic echo /torque_relay/torques
ros2 topic hz /torque_relay/torques
```

If everything is fine, start the relay. From now on the arm follows the controller. Push it gently
with a hand: it should feel like a soft spring.

```bash
ros2 run controller_manager spawner torque_relay --param-file \
  ~/franka_ros2_ws/install/vmc_franka/share/vmc_franka/config/torque_relay.yaml
```

Then move the goal, a few centimeters at a time:

```bash
ros2 topic pub --once /vmc/goal geometry_msgs/msg/Point "{x: 0.35, y: 0.0, z: 0.55}"
```

To stop, press Ctrl-C in the terminal of the node. The relay brakes the arm, which then stays where
it is. `ros2 control switch_controllers --deactivate torque_relay` releases it.

## If something is wrong

- **The rate is much lower than 1000 Hz.** The computer is too slow or too busy. Close other
  programs, and use the kernel that Franka recommends (`PREEMPT_RT`). A slower loop needs weaker
  dampers, as explained in [Tuning](tuning.md).
- **The arm stops with a reflex.** The driver prints the reason. If it is a discontinuity in the
  torques, lower `rate`. If it is a velocity, lower `fraction` in the controller.
- **Nothing happens.** With a namespace, for example `NS_1`, start the node in the same one:
  `ros2 run vmc_franka vmc_node.py --ros-args -r __ns:=/NS_1`.

## Where to go next

- [Real-time runs](real-time.md) explains the control loop and what can go wrong, for any robot.
- [Keep the robot within limits](safety.md) shows how to add other limits to the filter.
- [Learn the dynamics](learn-dynamics.md) improves the model with recordings of the real arm.
