"""The distances added for grasping (a rounded box, a torus, a superquadric) build from a file
what Python builds, and saved files carry their current values."""

import numpy as np

import virtualmodelcontrol as vmc
from virtualmodelcontrol.robots import helyx

rng = np.random.default_rng(5)

DISTANCES = """
robot: {template: helyx.arm, geometry: "145-145-145"}
coordinates:
  tip: {point: {s: 1.0}}
controller:
  elements:
    box:
      type: contact_spring
      coordinate:
        box_distance:
          point: tip
          center: [0.0, 0.0, 0.5]
          half_sizes: [0.02, 0.03, 0.04]
          width: 0.005
      stiffness: 100.0
    ring:
      type: contact_spring
      coordinate:
        torus_distance: {point: tip, center: [0.0, 0.0, 0.5], axis: [0, 0, 1], R: 0.05, r: 0.01}
      stiffness: 100.0
    blob:
      type: contact_spring
      coordinate:
        superquadric_distance: {point: tip, sizes: [0.03, 0.02, 0.04], exponents: [0.5, 1.0]}
      stiffness: 100.0
"""


def _load(tmp_path):
    path = tmp_path / "distances.yaml"
    path.write_text(DISTANCES, encoding="utf-8")
    return vmc.config.load(path)


def test_the_grasp_distances_build_what_python_builds(tmp_path):
    experiment = _load(tmp_path)

    arm = helyx.arm("145-145-145")
    tip = arm.point(s=1.0)
    ctrl = vmc.Mechanism("ctrl")
    box = vmc.BoxDistance(tip, [0, 0, 0.5], [0.02, 0.03, 0.04], width=0.005)
    ctrl.add("box", vmc.ContactSpring(box, 100.0))
    ring = vmc.TorusDistance(tip, [0, 0, 0.5], [0, 0, 1], 0.05, 0.01)
    ctrl.add("ring", vmc.ContactSpring(ring, 100.0))
    blob = vmc.SuperquadricDistance(tip, [0.03, 0.02, 0.04], [0.5, 1.0])
    ctrl.add("blob", vmc.ContactSpring(blob, 100.0))
    law = vmc.compile(vmc.VirtualMechanismSystem(arm, ctrl))

    assert list(experiment.mechanism.params) == list(ctrl.params)
    from_file = experiment.controllers["ctrl"].compiled
    p = law.live_values()
    for _ in range(5):
        q, v = rng.uniform(-0.3, 0.3, 9), rng.uniform(-0.1, 0.1, 9)
        for a, b in zip(from_file.law(q, v, [], p, 0.0), law.law(q, v, [], p, 0.0), strict=True):
            np.testing.assert_array_equal(np.array(a), np.array(b))


def test_saved_files_carry_the_grasp_distances_values(tmp_path):
    experiment = _load(tmp_path)
    elements = experiment.mechanism.components
    elements["box"].coord.width.value = 0.004
    elements["ring"].coord.R.value = 0.06
    elements["blob"].coord.exponents.value = [0.4, 1.0]
    data = vmc.config.load(experiment.save(tmp_path / "tuned.yaml")).to_dict()
    elements = data["controller"]["elements"]
    assert elements["box"]["coordinate"]["box_distance"]["width"] == 0.004
    assert elements["ring"]["coordinate"]["torus_distance"]["R"] == 0.06
    assert elements["blob"]["coordinate"]["superquadric_distance"]["exponents"] == [0.4, 1.0]
    assert "center" not in elements["blob"]["coordinate"]["superquadric_distance"]
