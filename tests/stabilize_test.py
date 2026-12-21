"""`stabilize()` iterates until the plant is stable unless a limit is requested."""

import inspect

from bsm2_python import BSM1OL, BSM2OL
from bsm2_python.bsm2_custom_layout import BSM2CustomLayout


def test_stabilize_has_no_iteration_limit_by_default():
    for cls in (BSM1OL, BSM2OL, BSM2CustomLayout):
        assert inspect.signature(cls.stabilize).parameters['max_iter'].default is None


def test_stabilize_stops_at_requested_limit():
    plant = BSM1OL(endtime=0.1, timestep=15 / 60 / 24)
    assert plant.stabilize(max_iter=3) is False
    assert plant.stabilized is False
