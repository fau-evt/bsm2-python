"""The PI controller starts from the sum of its integral and anti-windup integrator states."""

import pytest

from bsm2_python.bsm2.aerationcontrol import PID


def test_initial_integrator_states_set_the_first_output():
    pid = PID(
        k=2.0,
        t_i=1.0,
        t_d=0.0,
        t_t=0.5,
        offset=10.0,
        min_value=-100.0,
        max_value=100.0,
        setpoint=1.0,
        aw_init=3.0,
        int_init=-1.0,
    )
    # no control error: the output is the offset plus both initial states
    assert pid.output(1.0, 0.1) == pytest.approx(10.0 + 3.0 - 1.0)


def test_initial_states_default_to_zero():
    pid = PID(k=2.0, t_i=1.0, t_d=0.0, t_t=0.5, offset=10.0, min_value=-100.0, max_value=100.0, setpoint=1.0)
    assert pid.output(1.0, 0.1) == pytest.approx(10.0)
