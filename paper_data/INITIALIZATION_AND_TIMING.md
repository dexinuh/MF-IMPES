# Benchmark measurements

The benchmark configurations initialize pressure at cell centers using the compressible hydrostatic profile.

## Runtime

- MF-IMPES: `solver_wall_s`, measured after warm-up and before output export.
- Jutul-FIM: `simulation_call_seconds`, measured over the `simulate_reservoir` call after warm-up.

## Memory and profiling

We measure runtime, memory and stage timings in separate runs. GPU memory is the peak sampled per-process allocation from `nvidia-smi`, using sampling intervals of 0.2 s for MF-IMPES and 0.1 s for Jutul-FIM. Host memory is the process peak RSS after comparison export for MF-IMPES and at simulation end for Jutul-FIM.

See [reproduction instructions](../docs/REPRODUCE.md) for the benchmark commands.
