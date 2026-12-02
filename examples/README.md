# Example: homogeneous reservoir

The example generates an 8 × 8 × 8 grid with porosity 0.2, horizontal permeability 100 mD and vertical permeability 10 mD. CO2 is injected at 100 t/year for one day, followed by one day of shut-in.

From the repository root:

```bash
python examples/make_example.py
python src/taichi_kimberlina.py --input examples/example_grid.npz --out examples/output --arch cuda --days 2 --injection-days 1 --injection-rate 100 --comparison-interval-days 1 --no-save-states --no-plots
```

Use `--arch cpu` for CPU execution. The example output directory contains `summary.json`, `co2_mass_budget.csv` and `taichi_comparison_data_3d.npz`. Run `python src/taichi_kimberlina.py --help` for additional options.
