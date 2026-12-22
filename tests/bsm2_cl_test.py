"""Execution file for the BSM2 Closed Loop Test Case.
The test case is based on the BSM2 Benchmark Simulation Model No. 2 (BSM2) including the controllers.
But it runs the BSM2 model with dynamic influent data.

The MATLAB reference is the effluent of `bsm2_cl_test.slx` at its stop time, day 50. The simulation has to cover
the same 50 days with the same sensor noise file: an earlier day is a different point of the dynamic influent.
"""

import time

import numpy as np
from tqdm import tqdm

from bsm2_python.bsm2_cl import BSM2CL
from bsm2_python.log import logger


def test_bsm2_cl():
    bsm2_cl = BSM2CL(endtime=50, timestep=1 / 60 / 24, tempmodel=False, activate=False, use_noise=1)
    # the noise file covers 609 days and is searched in every step: keep only the simulated part (twice as fast)
    in_simtime = bsm2_cl.noise_timestep <= bsm2_cl.endtime + 1
    bsm2_cl.noise_so4 = bsm2_cl.noise_so4[in_simtime]
    bsm2_cl.noise_timestep = bsm2_cl.noise_timestep[in_simtime]

    start = time.perf_counter()
    for idx, _ in enumerate(tqdm(bsm2_cl.simtime)):
        bsm2_cl.step(idx)

    stop = time.perf_counter()
    logger.info('Dynamic closed loop simulation completed after: %s seconds', stop - start)
    logger.info('Effluent at t = %s d: \n%s', bsm2_cl.endtime, bsm2_cl.y_eff_all[-1, :])
    y_eff_matlab = np.array(
        [
            30.325155279916,
            0.700246902106201,
            5.70368210115735,
            0.139538406214234,
            10.170734195434,
            0.694338562640143,
            3.10834182764915,
            1.65315755118803,
            10.8355276819539,
            0.280568276679927,
            0.552589025343316,
            0.0102191557618448,
            4.54640264730173,
            14.8624763198212,
            21027.7298540125,
            11.4418804233311,
            0,
            0,
            0,
            0,
            0,
        ]
    )
    # largest deviation: 1.8 % (ammonium). Without integral action in the oxygen controller it is 25 %.
    np.testing.assert_allclose(bsm2_cl.y_eff_all[-1, :], y_eff_matlab, rtol=3e-2, atol=1e-6)


def test_bsm2_cl_random_noise_is_reproducible():
    runs = [BSM2CL(endtime=0.05, use_noise=2, noise_seed=seed) for seed in (1, 1, 2)]
    for bsm2_cl in runs:
        for idx, _ in enumerate(bsm2_cl.simtime):
            bsm2_cl.step(idx)
    klas = [bsm2_cl.kla4_a for bsm2_cl in runs]
    assert klas[0] == klas[1]
    assert klas[0] != klas[2]


if __name__ == '__main__':
    test_bsm2_cl()
