"""ProMPs: fit to a few demonstrations, the trajectory's mean and covariance, conditioning."""

import numpy as np
import pytest

from virtualmodelcontrol.learning import ProMP

Z = np.linspace(0.0, 1.0, 50)


def demo(amplitude, offset=0.0):
    """A closing motion of two values: an aperture and a wrist angle."""
    return np.stack([amplitude * (1 - Z**2) + offset, 0.2 * np.sin(np.pi * Z) + offset], 1)


def test_the_mean_of_identical_demos_is_the_demo():
    promp = ProMP(2).fit([(Z, demo(0.05))] * 3)
    assert promp.mean(Z) == pytest.approx(demo(0.05), abs=2e-3)
    assert np.all(np.linalg.eigvalsh(promp.cov(0.5)) < 1e-6)


def test_the_spread_of_the_demos_is_the_covariance():
    demos = [(Z, demo(a)) for a in (0.04, 0.05, 0.06, 0.07)]
    promp = ProMP(2).fit(demos)
    assert promp.mean(Z)[:, 0] == pytest.approx(demo(0.055)[:, 0], abs=2e-3)
    start, end = promp.cov(0.0)[0, 0], promp.cov(1.0)[0, 0]
    assert start > 100 * end  # the demos differ at the start, agree at the end
    assert np.sqrt(start) == pytest.approx(np.std([0.04, 0.05, 0.06, 0.07], ddof=1), rel=0.05)


def test_condition_passes_through_a_via_point():
    promp = ProMP(2).fit([(Z, demo(a)) for a in (0.04, 0.05, 0.06)])
    via = promp.condition(0.0, [0.065, 0.0])
    assert via.mean([0.0])[0] == pytest.approx([0.065, 0.0], abs=1e-4)
    assert via.cov(0.0)[0, 0] < 1e-6


def test_condition_on_context_follows_the_object_size():
    sizes = [0.04, 0.05, 0.06, 0.07, 0.08]  # [m], one per demo
    demos = [(Z, demo(s + 0.01)) for s in sizes]  # the aperture: size plus 10 mm
    promp = ProMP(2).fit(demos, contexts=sizes)
    for size in (0.045, 0.075):
        start = promp.condition_on_context(size).mean([0.0])[0, 0]
        assert start == pytest.approx(size + 0.01, abs=1e-3)
    with pytest.raises(ValueError, match="contexts"):
        ProMP(2).fit(demos).condition_on_context(0.05)
    with pytest.raises(ValueError, match="two demonstrations"):
        ProMP(2).fit(demos[:1])
