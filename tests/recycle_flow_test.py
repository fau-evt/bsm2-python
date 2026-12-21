"""Regression test for flow conservation when the internal recycle flow `qintr` changes (issue #11)."""

import numpy as np
import pytest

import bsm2_python.bsm2.init.asm1init_bsm1 as asm1init
from bsm2_python.bsm1_ol import BSM1OL

Q = 14


@pytest.mark.parametrize('qintr_after', [55000.0, 120000.0])
def test_settler_inflow_is_conserved_when_qintr_steps(qintr_after):
    plant = BSM1OL(endtime=0.1, timestep=15 / 60 / 24)
    n_steps = len(plant.simtime)
    for i in range(n_steps):
        plant.qintr = asm1init.QINTR if i < n_steps // 2 else qintr_after
        plant.step(i)

    # whatever enters the reactors through the internal recycle leaves them through it in the same step
    assert np.allclose(
        plant.y_out5_r_all[:, Q], [asm1init.QINTR] * (n_steps // 2) + [qintr_after] * (n_steps - n_steps // 2)
    )
    # so the settler only ever receives influent + return sludge
    assert np.allclose(plant.ys_in_all[:, Q], plant.y_in_all[:, Q] + asm1init.QR)
