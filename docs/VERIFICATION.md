# Testing

Run from the repository root:

```bash
python benchmarks/prepare_inputs.py --verify-only
python -m unittest discover -s tests
python examples/make_example.py
```

For a short CPU or GPU simulation, follow the [example](../examples/README.md).
To exercise the benchmark drivers on a GPU, prepare the selected grids and run:

```bash
python benchmarks/prepare_inputs.py --grid 2M --grid spe10
python benchmarks/run.py --case hydro_taichi --smoke
python benchmarks/run.py --case hydro_jutul --smoke
python benchmarks/run.py --case spe10_taichi --smoke
python benchmarks/run.py --case spe10_jutul --smoke
```

Each successful benchmark run writes a `SUCCESS` marker, run configuration and log to `results/<case>_smoke/`.

To plot the published benchmark metrics:

```bash
python plotting/replot_paper.py
```
