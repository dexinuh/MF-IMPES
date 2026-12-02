# MF-IMPES

A matrix-free GPU-accelerated IMPES solver for large-scale geological CO2 storage simulation.

Dexin Wang, Jie Chen and Jiefu Chen

MF-IMPES solves compressible, immiscible CO2–brine flow with gravity and relative permeability hysteresis. The implementation combines matrix-free pressure computation, fused PCG kernels and conservative explicit transport with dynamically activated block storage. The repository includes a JutulDarcy driver for the fully implicit reference calculations, the Kimberlina-derived and SPE10 benchmark inputs, and scripts for reproducing the numerical experiments and figures.

## Installation

The benchmarks use Linux, Python 3.11.13, Taichi 1.7.1, Julia 1.12.1, JutulDarcy 0.4.0 and CUDA 12.4 on an NVIDIA Tesla P100 (16 GB).

Install Python and the dependencies:

```bash
python -m pip install -r requirements.txt
```

For the JutulDarcy comparison, install Julia and instantiate the supplied environment:

```bash
julia --project=environment/jutul -e 'using Pkg; Pkg.instantiate()'
```

See [environment](environment/README.md) for version and GPU requirements.

## Quick start

Run a two-day simulation on an 8 × 8 × 8 synthetic grid:

```bash
python examples/make_example.py
python src/taichi_kimberlina.py --input examples/example_grid.npz --out examples/output --arch cuda --days 2 --injection-days 1 --injection-rate 100 --comparison-interval-days 1 --no-save-states --no-plots
```

For CPU execution, use `--arch cpu`. Outputs include the run summary, CO2 mass balance and pressure/saturation snapshots. See [example](examples/README.md).

## Reservoir benchmarks

Prepare the grids from the supplied geological inputs and list the experiment configurations:

```bash
python benchmarks/prepare_inputs.py
python benchmarks/run.py --list
```

Run the two-million-cell Kimberlina comparison:

```bash
python benchmarks/run.py --case hydro_taichi
python benchmarks/run.py --case hydro_jutul
```

Other case names are listed in [config/experiments.csv](config/experiments.csv). Use `--smoke` for a two-day test or `--dry-run` to display the launch command. On SLURM systems, adapt [slurm/run.sbatch](slurm/run.sbatch) to the available resources. Results are saved in `results/<case>/`.

| Setting | Value |
|---|---|
| Initial pressure | Compressible hydrostatic |
| Arithmetic | FP64 |
| MF-IMPES pressure step | 1 day |
| CFL coefficient | 0.5 |
| MF-IMPES squared-residual tolerance | 1e-7 |
| Jutul-FIM relative linear tolerance | 1e-7 |
| Transport block size | 8 × 8 × 8 |
| Kimberlina | 0.5–8 million cells; 500,000 t/year; 10 years injection + 10 years shut-in |
| SPE10 Model 2 | 60 × 220 × 85 cells; 439 t/year; 2 years injection + 2 years shut-in |

The experiment configuration file also defines the parameter sweeps, memory measurements and profiling runs. See [benchmark measurements](paper_data/INITIALIZATION_AND_TIMING.md) for the measurement definitions.

## Figures and supporting data

The [paper_data](paper_data/README.md) directory contains the numerical results used in Figures 5–7 and 9. Plot them with:

```bash
python plotting/replot_paper.py
```

Use `--figure 5` (or `6`, `7`, `9`) to plot a single figure. Figures are saved in `analysis/paper_figures/`. To regenerate the field plots (Figures 4 and 8) from simulation output, follow the [reproduction instructions](docs/REPRODUCE.md). The same guide covers Table 3 and Figures 1–3.

## Repository layout

| Directory | Contents |
|---|---|
| `src/` | MF-IMPES and Jutul-FIM drivers |
| `benchmarks/`, `config/` | Grid preparation and experiment configurations |
| `data/` | Geological inputs |
| `paper_data/` | Simulation results and benchmark metrics |
| `plotting/` | Analysis and figure scripts |
| `environment/` | Julia environment and dependency information |
| `examples/`, `tests/` | Small example and configuration tests |
| `slurm/`, `docs/` | Cluster launch example and reproduction instructions |

## Citation and license

Please cite the accompanying manuscript and the geological model references in [data/README.md](data/README.md). Software citation metadata are provided in `CITATION.cff`.

The software is distributed under the [MIT License](LICENSE). The synthetic Kimberlina model and simulation results in `paper_data/` are licensed under CC BY 4.0. The SPE10 inputs retain their upstream ODbL/DbCL licenses. See [LICENSES.md](LICENSES.md) for details.
