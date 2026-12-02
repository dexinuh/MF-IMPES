# Supporting numerical data

The CSV files contain the simulation results and benchmark metrics used in the manuscript. They are distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), subject to applicable upstream data rights. File checksums are listed in [PROVENANCE.md](PROVENANCE.md).

| Directory | Files | Manuscript |
|---|---|---|
| `sensitivity/` | `sensitivity_adjacent.csv`, `sensitivity_runs.csv` | Table 3 |
| `kimberlina/` | `kimberlina_compressible_metrics.csv`, `kimberlina_mass_budget.csv` | Figure 5, CO2 mass balance |
| `scalability/` | `kimberlina_scalability.csv`, `oom_evidence.txt` | Figure 6 |
| `workload/` | `runtime_breakdown.csv`, `block_activity.csv`, `workload_storage.csv` | Figure 7 |
| `spe10/` | `spe10_comparison_metrics.csv`, `spe10_performance.csv`, `spe10_mass_budget.csv` | Figure 9, performance and CO2 mass balance |

To regenerate Figures 5, 6, 7 and 9 from the supplied CSVs, run from the repository root:

```bash
python plotting/replot_paper.py
```

Outputs are saved in `analysis/paper_figures/`. No GPU is required for this step.

## Field data for Figures 4 and 8

The field plots use the paired comparison NPZ archives. Generate them using the `hydro_taichi`, `hydro_jutul`, `spe10_taichi` and `spe10_jutul` benchmark cases, or place existing archives in the corresponding `results/<case>/` directories. File names are `taichi_comparison_data_3d.npz` and `jutul_comparison_data_3d_fullgpu.npz`. Arrays use `(time,z,y,x)` ordering, pressure in bar and saturation as a fraction.

See [docs/REPRODUCE.md](../docs/REPRODUCE.md) for field-plot commands, metric calculation and performance analysis. New runs and analysis outputs are stored separately in `results/` and `analysis/`.

## Benchmark measurements

See [benchmark measurements](INITIALIZATION_AND_TIMING.md) for the initialization, runtime and memory definitions.
