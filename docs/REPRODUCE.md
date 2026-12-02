# Reproducing the numerical experiments

Run the commands below from the repository root. Prepare the input grids with `python benchmarks/prepare_inputs.py` and select benchmark cases from `config/experiments.csv`. Use `python plotting/replot_paper.py` to plot Figures 5–7 and 9 from the supplied CSV files. Use `python benchmarks/analyze_all.py` to analyze new simulations. Simulation outputs are stored in `results/` and derived outputs in `analysis/`.

## Figures 1–3: method and geological models

```bash
python plotting/plot_hysteresis_cageo.py --outdir analysis/figures
python plotting/plot_mf_impes_architecture_v3.py --outdir analysis/figures
python plotting/plot_geological_models_3d.py --kimberlina data/reservoir_data_3d.npz --spe10 data/spe10_model2.npz --outdir analysis/figures
```

## Table 3

Run the five `dt` and five `tol` cases. Each adjacent-pair error uses the finer parameter setting at day 730 as the reference.

```bash
python plotting/extract_sensitivity_adjacent.py --root results --outdir analysis/sensitivity
```

Outputs: `sensitivity_adjacent.csv`, `sensitivity_runs.csv`, `sensitivity_adjacent_rows.tex`.

## Figures 4 and 5: Kimberlina validation

Run the full `hydro_taichi` and `hydro_jutul` cases with annual output.

```bash
mkdir -p analysis/figures
python plotting/plot_figure4_hydrostatic.py \
  --taichi results/hydro_taichi/taichi_comparison_data_3d.npz \
  --jutul results/hydro_jutul/jutul_comparison_data_3d_fullgpu.npz \
  --out analysis/figures/fig04_kimberlina.pdf
python plotting/plot_figure5_spe_style.py \
  --taichi results/hydro_taichi/taichi_comparison_data_3d.npz \
  --jutul results/hydro_jutul/jutul_comparison_data_3d_fullgpu.npz \
  --out-dir analysis/kimberlina
```

The pressure color scale is calculated from the field extrema; set `--pressure-limit` to specify a fixed range. Figure 4 uses cell-center plume scatter and the well-crossing x-z pressure-change section. Figure 5 uses full-grid pressure and saturation errors, plume-union saturation errors, and IoU with threshold S>0.01. The metric CSV contains all 20 annual snapshots. Figure 5 outputs `fig_kimberlina_metrics.pdf`, `kimberlina_compressible_metrics.csv` and a summary.

The CO2 mass ledger records the mass residual and integrated boundary outflow. Summarize it with:

```bash
python plotting/mass_summary.py results/hydro_taichi/co2_mass_budget.csv
```

## Figure 6: computational scalability

Run the `scale` and `memory` groups separately.

```bash
python plotting/kimberlina_scalability_analysis_v3.py --root results --outdir analysis/scalability
```

Output: `analysis/scalability/figures/fig3_scalability.pdf` and source/metric CSVs.

## Figure 7: runtime and dynamic block storage

Run the five Taichi `scale` cases and five instrumented `profile` cases.

```bash
python plotting/extract_workload.py --outdir analysis/workload
python plotting/plot_workload_storage.py --analysis-dir analysis/workload --out analysis/figures/fig_workload_storage.pdf
```

Packed storage consists of four FP64 arrays of `8^3` values per reserved slot; the corresponding dense payload is `32*N` bytes for N cells. Allocated blocks include halo and previously activated blocks. Phase timings are synchronized. `Other` includes unclassified operations and profiling overhead.

## Figures 8 and 9: SPE10

Run `spe10` and `spe10_memory` (two cases each).

```bash
python plotting/spe10_analysis.py --root . \
  --case-npz data/grids/spe10.npz --mask-npz data/spe10_model2.npz \
  --outdir analysis/spe10
python plotting/mass_summary.py results/spe10_taichi/co2_mass_budget.csv
```

Outputs: `analysis/spe10/figures/fig4_spe10_extension.pdf`, `fig_spe10_metrics.pdf`, `spe10_comparison_metrics.csv`, performance CSV and summary. SPE10 field metrics exclude inactive rock cells.

## Checking runs

```bash
python -m unittest discover -s tests
```

For completed simulations, `run_record.json`, `SUCCESS` and `console.log` record the configuration and run status. Comparison archives can be large; use a scratch disk with sufficient free space. See [testing](VERIFICATION.md) for smoke tests.
