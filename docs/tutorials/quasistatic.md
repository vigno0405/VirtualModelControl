---
file_format: mystnb
kernelspec:
  name: python3
keywords: gains, MPC, model predictive control, retune
---

# Quasi-static tuning

The best values for the springs of a controller depend on where the robot is and on what it has to
do. If the target moves, or an obstacle appears, they have to be found again. Quasi-static tuning
does this while the robot moves, about ten times per second.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

```{code-cell} python
:tags: [remove-input]
from schematics import quasistatic
quasistatic.figure();
```

To be fast enough, it ignores the inertia of the robot. The figure shows what this means. The real
robot, with its mass (gray), goes a little too far and comes back. The prediction without inertia
(blue) slides down around the hill. Its last step (red) is a very long one, and it shows where the
robot comes to rest, which is the same place.

It is the right method for robots that move slowly and have a lot of damping, like a soft arm. If
the inertia matters, plan the motion in advance instead. [Planning with the full
dynamics](optimize.md#which-method-to-use) has a table that compares the two.

## The steps

Every use of quasi-static tuning has the same five steps, and the pages below go through them:

1. **Build the controller**, and give `scope="stage"` to the Params to tune, so that they can change
   while it runs.
2. **Predict the motion** with `opt.QuasiStatic`. Its `steps` are the names of these Params.
3. **Describe the task.** A `Cost` says where the robot should stop, and `Change` keeps the Params
   close to their current values. For an obstacle, add a soft `Bound` on the distance, and springs
   that [can keep it](../concepts/quasistatic.md#springs-that-can-keep-the-clearance).
4. **Limit the energy.** Put the controller inside a `Tank`, and tell the optimizer with
   `TankBudget`.
5. **Repeat it** with an `opt.Retuner`, which solves the problem from the measured configuration and
   writes the result into the controller.

## The pages

All of them use the same soft arm. Read the first two in order:

- [At the start](quasistatic-start.md) covers the steps 1 to 3. A spring pulls the tip of the arm,
  and the tuning finds where it should pull, once, before the motion.
- [While the robot moves](quasistatic-online.md) covers the steps 4 and 5. The tuning is repeated
  ten times per second, and the target moves.
- [Around an obstacle](quasistatic-obstacles.md) adds a ball between the arm and the target. The
  springs are tuned in two stages, on the model before the motion and from the measurements while
  it goes on, which corrects the errors of the model.
- [The theory](../concepts/quasistatic.md) explains why it works, how to choose the springs near an
  obstacle, and when to trust it.
