---
nosearch: true
---

# Roadmap

What was planned for the library is built. 2.5.0 is the last large release: after it come fixes
only, as 2.5.x, and the [changelog](changelog.md) lists what each release brought.

## To check on the robots

Some numbers in the robots' templates are assumptions, or have two sources that disagree. Each
needs a measurement on the robot:

- **ADAPT hand, grasp templates:** the breakaway torque (0.045 N·m on every motor), the force
  limit (3 N per contact) and the skin (8 mm) of `adapt.hand_map()`. The pulses of `Slip` have
  run only in simulation.
- **ADAPT hand, thumb tip:** the robot's site is (0, 0, 0.0175) m in the last joint frame, the
  point the hand's controllers attach to, beside the last phalanx. The end of the phalanx is
  about (−0.025, 0, 0) m, which the hand map uses.
- **ADAPT finger, distal phalanx:** it weighs 0.025 kg in the finger's template and 0.0025 kg in
  the hand's.
- **Helyx arms, gravity compensation:** about 20 % stronger than in the lab's code from before
  the library, whose arc formula was corrected; not yet compared on an arm.
- **Helyx arm on its side (`145-145-145`):** its stiffness and damping were identified on another
  arm. `identification.Steps` identifies them on this one.
- **Hanging Helyx arm (`145-290-290`):** `helyx.hardware` has the motor IDs 1 to 9, from the arm's
  start script; the arm's documentation says 11 to 19.
