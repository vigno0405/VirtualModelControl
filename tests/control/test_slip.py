"""The Slip output stage: pulse timing, zero mean, the ramp, and its place among the stages."""

import numpy as np
import pytest

import virtualmodelcontrol as vmc
from virtualmodelcontrol.control import Slip, TorqueLimit
from virtualmodelcontrol.control.output import apply


def meas(t):
    return vmc.Signals(t, motor_position=np.zeros(2), motor_velocity=np.zeros(2))


def test_pulses_come_at_the_start_of_each_half_period():
    slip = Slip(0.04, ramp=0.0)
    u = np.zeros(2)
    slip(u, meas(10.0))  # the first call starts the clock
    for t, expected in [(0.0, 0.06), (0.019, 0.06), (0.02, 0.0), (0.099, 0.0), (0.1, -0.06),
                        (0.119, -0.06), (0.12, 0.0), (0.2, 0.06), (1.31, -0.06)]:  # fmt: skip
        assert slip(u, meas(10.0 + t)) == pytest.approx([expected, expected]), t


def test_the_pulses_have_zero_mean_over_a_period():
    slip = Slip([0.04, 0.05], ramp=0.0)
    t = np.arange(0.0, 0.2, 1e-4)
    pulses = np.array([slip.offset(x) for x in t])
    assert pulses.mean(axis=0) == pytest.approx([0.0, 0.0], abs=1e-12)
    assert pulses.max(axis=0) == pytest.approx([0.06, 0.075])


def test_the_pulses_ramp_in():
    slip = Slip(0.04)  # 3 s ramp
    assert slip.offset(0.0) == pytest.approx(0.0)
    assert slip.offset(1.401) == pytest.approx(1.401 / 3 * 1.5 * 0.04)
    assert slip.offset(3.201) == pytest.approx(1.5 * 0.04)


def test_reset_starts_again_and_enable_picks_motors():
    slip = Slip(0.04, ramp=0.0, enable=[True, False])
    slip(np.zeros(2), meas(5.0))
    assert slip(np.zeros(2), meas(5.1)) == pytest.approx([-0.06, 0.0])
    slip.reset()
    assert slip(np.zeros(2), meas(7.0)) == pytest.approx([0.06, 0.0])


def test_the_limit_after_slip_still_holds():
    stages = [Slip(0.04, factor=3.0, ramp=0.0), TorqueLimit(0.1)]
    out = apply(stages, np.array([0.08, -0.08]), meas(0.0))
    assert out == pytest.approx([0.1, 0.04])


def test_bad_values_are_refused():
    with pytest.raises(ValueError, match="between 0 and 3"):
        Slip(0.04, factor=4.0)
    with pytest.raises(ValueError, match="half a period"):
        Slip(0.04, pulse=0.15)
    assert vmc.core.registry.get("output", "slip") is Slip
