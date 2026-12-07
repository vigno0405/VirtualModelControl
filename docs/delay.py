"""A simulated plant whose commands arrive late, as on a robot behind a slow loop."""

from collections import deque

import numpy as np

import virtualmodelcontrol as vmc


class Delayed:
    """Wraps a simulated ``plant``: each command reaches it ``delay`` [s] late, rounded to
    whole control periods ``dt`` [s], at least one."""

    def __init__(self, plant, delay, dt):
        self.plant = plant
        steps = max(1, round(float(delay) / dt))
        self.queue = deque([np.zeros_like(plant.u)] * steps)

    @property
    def t(self):
        return self.plant.t

    def read(self):
        return self.plant.read()

    def write(self, cmd):
        self.queue.append(np.array(cmd["motor_torque"], dtype=float))
        late = self.queue.popleft()
        self.plant.write(vmc.Signals(self.t, motor_torque=late))

    def advance(self, dt):
        self.plant.advance(dt)

    def close(self):
        self.plant.close()
