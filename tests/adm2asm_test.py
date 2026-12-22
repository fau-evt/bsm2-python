"""Keeps the nitrogen check of the ADM1 to ASM1 interface in line with MATLAB (adm2asm_v3_bsm2.c)."""

import numpy as np
import pytest

import bsm2_python.bsm2.init.adm1init_bsm2 as adm1init
from bsm2_python.bsm2.adm1_bsm2 import adm2asm

FNAA, FNXC, FNBAC, FXNI, FRXS_AS = 1, 2, 3, 4, 11  # indices in INTERFACEPAR
S_IN, X_SU = 10, 16
T_OP = 308.15


def test_nitrogen_check_uses_fnaa_like_matlab():
    par = np.array(adm1init.INTERFACEPAR, dtype=float)
    par[FNBAC] = 0.03  # N-poor biomass: S_IN is needed to form XS (never the case with the BSM2 parameters)
    biomass = 1000.0  # g COD/m3
    nobio = biomass * (1 - par[FRXS_AS])
    remaincod = biomass - nobio - (biomass * par[FNBAC] - nobio * par[FXNI]) / par[FNXC]
    assert remaincod > 0

    y_in2 = np.zeros(35)
    y_in2[X_SU] = biomass / 1000
    y_in2[33] = 7.0  # pH

    y_in2[S_IN] = 1.01 * remaincod * par[FNAA] / 14000
    assert np.isfinite(adm2asm(y_in2, T_OP, par)).all()

    y_in2[S_IN] = 0.99 * remaincod * par[FNAA] / 14000  # still enough if XS formation (fnxc) were the criterion
    assert y_in2[S_IN] * 14000 / par[FNXC] > remaincod
    with pytest.raises(ValueError, match='Not enough nitrogen'):
        adm2asm(y_in2, T_OP, par)


def test_nitrogen_check_is_not_reached_with_bsm2_parameters():
    par = adm1init.INTERFACEPAR
    nobio = 1 - par[FRXS_AS]
    assert (par[FNBAC] - nobio * par[FXNI]) / par[FNXC] > 1 - nobio
