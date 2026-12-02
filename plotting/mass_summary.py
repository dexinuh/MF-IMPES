#!/usr/bin/env python3
"""Summarize the CO2 mass balance from an MF-IMPES run."""
import argparse,csv,json,math
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('csv',type=Path);a=p.parse_args()
with a.csv.open() as f:rows=list(csv.DictReader(f))
if not rows:raise ValueError('Empty mass budget')
keys=['mass_residual_kg','mass_relative_error','injected_co2_kg','stored_co2_kg','boundary_net_out_co2_kg']
for k in keys:
    if not all(math.isfinite(float(r[k])) for r in rows):raise ValueError(f'Nonfinite {k}')
print(json.dumps(dict(records=len(rows),maximum_absolute_residual_kg=max(abs(float(r[keys[0]])) for r in rows),maximum_relative_residual=max(abs(float(r[keys[1]])) for r in rows),final_injected_kg=float(rows[-1][keys[2]]),final_stored_kg=float(rows[-1][keys[3]]),final_net_boundary_outflow_kg=float(rows[-1][keys[4]])),indent=2))
