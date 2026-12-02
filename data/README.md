# Geological benchmark inputs

This directory contains the three benchmark inputs. File checksums are listed in `SHA256SUMS.txt`. Run `python benchmarks/prepare_inputs.py --verify-only` to verify them, and `python benchmarks/prepare_inputs.py` to generate the benchmark grids.

| File | Role | License |
|---|---|---|
| `reservoir_data_3d.npz` | Kimberlina-derived synthetic base grid (200 × 100 × 100; 20 × 40 × 50 m cells) | CC BY 4.0 |
| `spe10_model2.npz` | SPE10 rock properties and active mask | ODbL 1.0 / DbCL 1.0 |
| `spe10_case_4yr_hyst.npz` | SPE10 simulation input, including the well and injection configuration | ODbL 1.0 / DbCL 1.0, as applicable |

## Kimberlina-derived synthetic model

We constructed the synthetic reservoir model using the hydrogeological parameters in Table 1 of Alumbaugh et al. (2024). The NPZ contains porosity and directional permeability on a 200 × 100 × 100 base grid. The grid preparation script resamples these fields to the five benchmark resolutions. The model is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Reference: Alumbaugh, D., Gasperikova, E., Crandall, D., Commer, M., Feng, S., Harbert, W., Li, Y., Lin, Y., and Samarasinghe, S. (2024). The Kimberlina synthetic multiphysics dataset for CO2 monitoring investigations. *Geoscience Data Journal*, 11, 216–234. https://doi.org/10.1002/gdj3.191. The associated NETL dataset is https://doi.org/10.18141/1887287.

## SPE10 Model 2

We converted the geological properties from [SPE10 Model 2](https://github.com/OPM/opm-data/tree/master/spe10model2) in the Open Porous Media (OPM) data repository to NumPy NPZ format. The simulation case adds the well location, completion, injection schedule and initial pressure. The derived database is made available under the [Open Database License 1.0 (ODbL)](https://opendatacommons.org/licenses/odbl/1-0/); rights in the individual database contents are under the [Database Contents License 1.0 (DbCL)](https://opendatacommons.org/licenses/dbcl/1-0/), as applicable. Source repository: https://github.com/OPM/opm-data. See [license notices](licenses/README.md).

Reference: Christie, M. A., and Blunt, M. J. (2001). Tenth SPE comparative solution project: A comparison of upscaling techniques. https://doi.org/10.2118/66599-MS.

## Array conventions

Rock arrays use `(nx, ny, nz)` (x,y,z); `poro` is a fraction, permeability `kx,ky,kz` in mD, `dx,dy,dz` in metres. Indices in case metadata are zero-based. Output snapshots use `(time,z,y,x)` with pressure in bar and saturation as a fraction. `p0_bar_z` stores depth-wise pressure in bar. Input preparation resamples Kimberlina rock properties at cell centers using nearest neighbors, retains the SPE10 rock properties, and evaluates the analytic compressible hydrostatic profile. The SPE10 case's embedded pressure-step/output-interval metadata are overridden by the benchmark configuration (1 day MF-IMPES pressure step; 73-day output interval).

The three input files are included in the repository. Generated grids and simulation outputs are excluded from version control.
