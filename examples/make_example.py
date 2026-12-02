#!/usr/bin/env python3
"""Create a small homogeneous synthetic input for a two-day usage example."""
from pathlib import Path
import numpy as np

shape = (8, 8, 8)
dx, dy, dz = 20.0, 20.0, 10.0
z = (np.arange(shape[2], dtype=np.float64) + 0.5) * dz
p0 = 100.0 - np.log1p(-4.4e-5 * 1000.0 * 9.80665e-5 * z) / 4.4e-5
path = Path(__file__).resolve().parent / 'example_grid.npz'
np.savez_compressed(path, nx=shape[0], ny=shape[1], nz=shape[2],
                    dx=dx, dy=dy, dz=dz, poro=np.full(shape, 0.2),
                    kx=np.full(shape, 100.), ky=np.full(shape, 100.),
                    kz=np.full(shape, 10.), p0_bar_z=p0)
print(path)
