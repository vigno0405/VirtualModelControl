"""An experiment file with a ``grasp`` section builds the template that Python builds, puts the
object on the simulated hand, and its run logs the phase, the gates and the forces."""

import numpy as np
import pytest

import virtualmodelcontrol as vmc
from virtualmodelcontrol.robots import adapt

rng = np.random.default_rng(3)

FILE = {
    "robot": {"template": "adapt.hand"},
    "grasp": {
        "family": "precision_pad",
        "hand": "adapt",
        "object": {"primitive": {"type": "sphere", "size": [0.02]}, "mass": 0.05},
        "vf2": ["index", "middle"],
        "duration": 0.2,
    },
    "experiment": {
        "plant": {
            "type": "simulation",
            "dynamics": {"template": "adapt.add_dynamics", "damping": 0.01},
            "object": {"stiffness": 3000.0},
        },
        "rate": 330,
        "duration": 0.1,
    },
}


def test_a_grasp_file_builds_what_python_builds():
    experiment = vmc.config.load(FILE)

    robot = adapt.add_dynamics(adapt.hand(), damping=0.01)
    hand = adapt.hand_map(robot)
    ball = {"primitive": {"type": "sphere", "size": [0.02]}, "mass": 0.05}
    template = vmc.grasp.compile("precision_pad", hand, ball, vf2=["index", "middle"])
    center = template.params["pose.position"].value
    for name, site in hand.sites.items():
        pad = robot.point(site.site, offset=site.offset)
        gap = vmc.SphereDistance(pad, center, 0.02 + site.skin)
        robot.add(f"ball.{name}", vmc.ContactSpring(gap, 3000.0))
    law = vmc.compile(vmc.VirtualMechanismSystem(robot, template.mechanism))

    assert experiment.template.vf2 == template.vf2
    assert list(experiment.mechanism.params) == list(template.mechanism.params)
    from_file = experiment.controllers[experiment.name].compiled
    p_file, p = from_file.live_values(), law.live_values()  # the robot's own Params count too
    n = robot.model.space.nq
    for _ in range(3):
        q, v = rng.uniform(0.0, 0.5, n), rng.uniform(-0.1, 0.1, n)
        out = zip(from_file.law(q, v, [], p_file, 0.0), law.law(q, v, [], p, 0.0), strict=True)
        for a, b in out:
            np.testing.assert_allclose(np.array(a), np.array(b), atol=1e-12)

    # the simulated hand feels the ball as the tutorial's does, here holding it
    plants = vmc.sim.ModelPlant(experiment.robot), vmc.sim.ModelPlant(robot)
    for plant in plants:
        plant.reset((template.grasped(), np.zeros(n)))
    a, b = (plant.elements() for plant in plants)
    for name in hand.sites:
        for quantity in ("y", "force"):
            got, want = a[f"object.{name}"][quantity], b[f"ball.{name}"][quantity]
            np.testing.assert_allclose(got, want, atol=1e-9, err_msg=f"{name} {quantity}")
    assert min(a[f"object.{site}"]["y"][0] for site in template.sites) < 1e-3


def test_a_grasp_run_logs_the_phase_the_gates_and_the_forces():
    rows = vmc.config.load(FILE).run().arrays()
    assert {"phase", "gate/contact", "gate/shape", "force/thumb.tip"} <= set(rows)
    assert rows["phase"][0, 0] == 0.0 and np.all(np.diff(rows["phase"][:, 0]) >= 0)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"controller": {"elements": {}}}, "not both"),
        ({"grasp": {**FILE["grasp"], "stiff": 1}}, "neither an option"),
        ({"swaps": {"other": {"elements": {}}}}, "its own phases"),
    ],
)
def test_a_grasp_file_says_what_is_wrong(change, message):
    with pytest.raises(ValueError, match=message):
        vmc.config.load({**FILE, **change})


@pytest.mark.parametrize(
    ("family", "across"), [("power_palm_abducted", 0.08), ("precision_pad", 0.06)]
)
def test_every_pad_presses_a_disk_where_compile_places_it(family, across):
    disk = {"type": "cylinder", "size": [across / 2, 0.015]}
    grasp = {"hand": "adapt", "object": {"primitive": disk, "mass": 0.05, "family": family}}
    settings = {**FILE["experiment"], "duration": 5.0}
    experiment = vmc.config.load(
        {**FILE, "grasp": {**grasp, "duration": 1.5}, "experiment": settings}
    )
    assert experiment.template.vf2 == ("index", "middle", "ring", "pinky")
    rows = experiment.run().arrays()
    plant = vmc.sim.ModelPlant(experiment.robot)
    plant.reset((rows["q"][-1], np.zeros_like(rows["q"][-1])))
    pushes = plant.elements()
    hand, ps = experiment.template.hand, experiment.template.params
    F = float(ps["contact.max_force"].value)
    for site, rest in experiment.template.rests().items():
        k = float(ps[f"contact.stiffness.{site}"].value)
        force = vmc.grasp.contact_force(rest + hand.sites[site].skin, k, F)  # stopped a skin out
        assert abs(pushes[f"object.{site}"]["force"][0]) == pytest.approx(force, rel=0.1), site
