# Changelog

<h2> Version 0.0.19 (development) </h2>

- The nitrogen check in the ADM1-to-ASM1 interface uses `fnaa` again, as in the MATLAB reference
  (`adm2asm_v3_bsm2.c`). PR #13 had changed it to `fnxc` in 0.0.17. No effect on results with the BSM2 parameters.
- The closed-loop test compares day 50 with MATLAB's day 50, with a tolerance of 3 % instead of 30 %. It used to
  compare day 5 with day 50, so it did not notice that the PI controller did not integrate (fixed in 0.0.17).
- Bugfix: `Evaluation.export_data` keeps the columns aligned when a data object has fewer rows than a later one.
  It used to write two separators per empty cell, which shifted the later values to the right.

<h2> Version 0.0.18 (development) </h2>

- Publishing a GitHub release now builds, checks and uploads the package to PyPI (`pypi-publish.yml`, using PyPI
  Trusted Publishing).
- Bugfix: the source distribution keeps the `src` layout, so a wheel can be built from it. 0.0.17 was released
  as a wheel only.
- No changes to the simulation code compared to 0.0.17.

<h2> Version 0.0.17 (development) </h2>

- **Python 3.12–3.15 are supported; Python 3.10 (end of life since October 2026) and 3.11 are dropped.**
  The development environment, Docker image and Read the Docs build use Python 3.14.
- Runtime dependencies have lower bounds: `numpy>=1.26`, `scipy>=1.11.2`, `numba>=0.59`, `matplotlib>=3.8`,
  `control>=0.10`, `tqdm>=4.66` (the oldest releases with Python 3.12 support, tested).
- Updated development tooling: ruff 0.17, mypy 2.5, MkDocs Material 9.8 and pymdown-extensions 14 (fixes the ReDoS
  advisory for pymdown-extensions ≤ 11.0.0), pre-commit hooks, and GitHub Actions on the Node 24 runtime.
- **Changes closed-loop results:** PI controllers now integrate. The integral and anti-windup terms accumulate
  between steps, and the integrator starts from `int_init + aw_init` (#7, PR #8). Gains tuned on earlier versions
  may need retuning.
- Bugfix: the internal recycle flow is conserved when `qintr` changes between steps (BSM1, BSM2, custom layout),
  and recycle/return flows are set correctly at step 0 (#11, PR #12).
- Bugfix (PR #12): settler uses the clamped return/waste flows, zeroes only particulates for TSS-free inflow and
  computes the top-layer sludge blanket from TSS; an integer `evaltime` evaluates the last N days; `timesteps`
  matches `simtime`; `get_violations()` integrates the actual time steps; BSM1CL/BSM1PS sensors get independent
  noise; `timestep=None` works with `use_noise` 0 and 2.
- New: `stabilize(max_iter=...)` stops after `max_iter` iterations if given (default: until stable).
- Bugfix (PR #13): carbon addition dilutes `X_I`; `XD5` is zeroed when `activate=False`; ADM1 and primary clarifier
  instances no longer share state; primary clarifier internal TSS from the tank states; ADM1-to-ASM1 nitrogen check
  uses `fnxc`; methane LHV 13.89 kWh/kg; `get_t_op()` rewritten (returns K); zero-flow/zero-volume guards;
  `Evaluation` keeps per-column units.
- Bugfix (PR #14), **changes `BSM2OLEM` economics:** electricity income/cost in MWh and CAPEX/OPEX per hour; heat net
  driven by power (kW); fermenter temperature in °C; compressor exponent (κ−1)/κ, sized from gas production and
  counted in the electricity demand; biogas in dry Nm³; mass-weighted gas `cp` and `kappa`; N₂/CO₂ molar masses;
  biogas storage mixes by volume and tracks inflow, outflow and tendency.
- Bugfix: the final OCI is no longer plotted as a time series (PR #10).
- Sludge production and OCI keep the MATLAB BSM2 definition of the digester TSS (column 14 of the ADM1 output),
  so they stay comparable with published BSM2 results.

<h2> Version 0.0.16 (development) </h2>
- Bugfix: `step` method for BSM2OLEM fixed. Now works with attribute instead of parameter `stabilize`.
- Moving to GitHub for development and issue tracking.

<h2> Version 0.0.15 (development) </h2>

- Bugfix: step method now independent of `stabilize` parameter.

<h2> Version 0.0.14 (development) </h2>

- Add `BSM1` support - currently not validated! Use on your own risk!

<h2> Version 0.0.13 (development) </h2>

- improve documentation further, fix overall layout not displaying correctly in PyPI

<h2> Version 0.0.9 (development) </h2>

- improve documentation, update to `readthedocs` theme

<h2> Version 0.0.5 (development) </h2>

- improve documentation and examples

<h2> Version 0.0.1 (development) </h2>

- First pre-alpha release
