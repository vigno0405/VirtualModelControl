---
nosearch: true
---

# Roadmap

Everything that was planned for the library is there. New parts are added when a project of the lab
needs them, as in versions 3.5.0 and 3.6.0 for the Franka arm, the safety filter and the learning.
The [changelog](changelog.md) says what is new in each version.

## To check on the robots

Some numbers in the models of the robots are still assumptions, or come from two sources that don't
agree. They have to be measured on the robots:

- **Franka FR3.** The controllers, the safety filter and the ROS 2 package of [Run on the real
  Franka](../tutorials/franka-real.md) have been tried only in simulation.
- **ADAPT hand, grasp templates.** In `adapt.hand_map()`, the breakaway torque (0.045 N·m for every
  motor), the largest contact force (3 N) and the thickness of the skin (8 mm) are assumptions. The
  pulses of `Slip` have been tried only in simulation.
- **ADAPT hand, fingertips.** They are placed along the last phalanx, 25 mm from the last joint of
  the thumb and 17.5 mm from that of the fingers. The direction comes from the geometry of the hand,
  but nobody has measured the lengths.
- **ADAPT finger, last phalanx.** It weighs 0.025 kg in the model of the finger, and 0.0025 kg in
  the model of the hand.
- **Helyx arms, gravity compensation.** It is about 20 % stronger than in the code that the lab used
  before this library, because the formula of the arc was corrected. The two haven't been compared
  on a real arm yet.
- **Helyx arm on its side (`145-145-145`).** Its stiffness and damping were identified on another
  arm. `identification.Steps` can identify them on this one.
- **Hanging Helyx arm (`145-290-290`).** In `helyx.hardware` the motors have the IDs from 1 to 9, as
  in the start script of the arm. The documentation of the arm says 11 to 19.
