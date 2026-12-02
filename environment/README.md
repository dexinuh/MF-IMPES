# Dependencies

Use Python 3.11.13 and Julia 1.12.1 to match the benchmark environment. From the repository root:

```bash
python -m pip install -r requirements.txt
julia --project=environment/jutul -e 'using Pkg; Pkg.instantiate()'
```

The Julia project and manifest specify JutulDarcy 0.4.0, Jutul 0.5.5 and CUDA.jl 6.4.2. CUDA preferences specify runtime 12.4. GPU simulations require an NVIDIA GPU and a compatible driver. Check the CUDA environment with:

```bash
nvidia-smi
julia --project=environment/jutul -e 'using CUDA; CUDA.versioninfo()'
```

Set `JULIA_BIN`, `JUTUL_PROJECT` or `PAPER_PYTHON` to use an existing installation. Plotting the supplied CSV files requires only the Python dependencies. See [testing](../docs/VERIFICATION.md) for short CPU and GPU runs.
