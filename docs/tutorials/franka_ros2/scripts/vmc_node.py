#!/usr/bin/env python3
"""Reads the joints of the arm, computes the torques with the library, and publishes them."""

import gc

import numpy as np
import rclpy
from geometry_msgs.msg import Point
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
from vmc_controller import ARM, make_controller

import virtualmodelcontrol as vmc


class VMCNode(Node):
    def __init__(self):
        super().__init__("vmc")
        self.controller = make_controller()
        self.order = None  # where each joint is in the messages
        self.publisher = self.create_publisher(Float64MultiArray, "torque_relay/torques", 1)
        # every period of the arm (/joint_states is slower)
        self.create_subscription(JointState, "franka/joint_states", self.on_state, 1)
        self.create_subscription(Point, "~/goal", self.on_goal, 1)

    def on_state(self, message):
        first = self.order is None
        if first:
            self.order = [message.name.index(name) for name in ARM.model.joint_names]
        t = message.header.stamp.sec + 1e-9 * message.header.stamp.nanosec
        q = np.array(message.position)[self.order]
        v = np.array(message.velocity)[self.order]
        reading = vmc.Signals(t, motor_position=q, motor_velocity=v)
        if first:  # the goal is where the flange is now, so nothing moves
            here = vmc.Kinematics(ARM).position(q, "flange")
            self.controller.set({"ctrl.reach.goal": here})
            self.controller.reset(t, reading)
        u = self.controller.step(t, reading)["motor_torque"]
        self.publisher.publish(Float64MultiArray(data=u.tolist()))

    def on_goal(self, point):
        self.controller.set({"ctrl.reach.goal": [point.x, point.y, point.z]})


def main():
    rclpy.init()
    node = VMCNode()
    gc.collect()
    gc.disable()  # no pauses to collect garbage while the arm moves
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass  # without new torques, the relay brakes the arm


if __name__ == "__main__":
    main()
