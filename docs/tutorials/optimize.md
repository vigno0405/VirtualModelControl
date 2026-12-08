---
file_format: mystnb
kernelspec:
  name: python3
keywords: optimization, trajectory, plan, gains
---

# Planning with the full dynamics

In the previous tutorials the stiffness of the springs was chosen by hand. Here an optimization
chooses it. It plans the whole motion before the robot moves, together with the springs that produce
it, and takes everything into account, including the inertia of the robot.

## Which method to use

There are two ways to optimize a controller:

| | Planning with the full dynamics | [Quasi-static tuning](quasistatic.md) |
| --- | --- | --- |
| **When it runs** | Once, before the motion | Again and again, while the robot moves |
| **Inertia** | Included | Left out |
| **Time for a solution** | From a fraction of a second to minutes | Tens of milliseconds |
| **Good for** | Fast motions, motions that repeat, impacts, controllers with moving parts, a precise prediction of the path | Slow robots with a lot of damping, targets and obstacles that move |

For a robot that moves slowly, such as a soft arm, start with quasi-static tuning. Plan with the
full dynamics when the inertia matters, or when the path has to be known in advance.

## The steps

Every plan has the same five steps:

1. **Build the controller**, and give `bounds` to the Params that the optimizer can choose.
2. **Describe the motion** with `opt.Collocation`: where it starts, how long it lasts, and how many
   nodes it has.
3. **Describe the task.** A `Cost` says what the robot should do, `Effort` keeps the torques small,
   and a `Bound` says what must not happen.
4. **Solve it** with `problem.solve()`, and check that `plan.converged` is true.
5. **Check it in simulation** before using it on a robot. `plan.apply` writes the result into a
   controller.

## The pages

Read the first two in order. The others are independent, and each of them starts from zero:

- [How collocation works](optimize-collocation.md) explains the method in one page.
- [A first motion](optimize-motion.md) goes through the five steps with a soft arm. It also finds
  where the spring should pull, and adds a limit.
- [Around an obstacle](optimize-obstacles.md) plans a motion that keeps its distance, and lets the
  optimizer decide which springs it needs.
- [With a contact](optimize-contact.md) lands a fingertip on a table without hitting it.
- [Motions that repeat](optimize-periodic.md) finds a cycle and how long it lasts.
- [Controllers with virtual states](optimize-states.md) plans a controller that has moving parts of
  its own.
- [Advice and solvers](optimize-solvers.md) says what to do when a plan looks wrong, and compares
  the solvers.
