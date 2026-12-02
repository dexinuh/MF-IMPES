"""Matrix-free 3D IMPES solver for compressible CO2–brine flow (FP64).

Pressure and PCG fields use full-grid storage. Saturation, saturation history
and the inflow limiter use packed 8^3 blocks with dynamic capacity growth.
The explicit transport update conserves CO2 mass through shared face fluxes,
pressure-density rescaling and boundary-flux accounting. Saturation bounds
and the mass residual are monitored separately.
"""

import taichi as ti
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from dataclasses import dataclass, field
import os
import time
import argparse
import json
import sys
import resource
import subprocess
import threading
import hashlib
from pathlib import Path
from dataclasses import asdict
from numpy.lib.format import open_memmap
import tempfile
import csv
import shutil

FLOAT_TYPE = ti.f64


@dataclass
class WellConfig:
    i: int
    j: int
    start_k: int
    end_k: int
    tons_per_year: float


@dataclass
class SimConfig:
    Nx: int
    Ny: int
    Nz: int
    dx: float
    dy: float
    dz: float
    pressure_dt: float = 1.0
    total_days: float = 2190.0
    injection_days: float = 1095.0
    enable_animation: bool = True
    anim_dt: float = 30.0
    rho_w: float = 1000.0
    rho_c: float = 630.0
    rho_c_surface: float = 650.0
    mu_w: float = 1.0
    mu_c: float = 0.05
    P_top_init: float = 100.0
    c_w: float = 4.4e-05
    c_c: float = 0.001
    p_ref: float = 100.0
    S_wirr: float = 0.2
    S_cr_drain: float = 0.1
    S_cr_imb: float = 0.25
    n_w: float = 2.0
    n_c_drain: float = 2.0
    n_c_imb: float = 3.0
    wells: list[WellConfig] = field(default_factory=list)
    plot_y_slices: list[int] = field(default_factory=list)
    plot_x_slices: list[int] = field(default_factory=list)
    storage: str = "compact"
    block_size: int = 8
    pressure_tol: float = 1e-05
    pressure_max_iters: int = 2000
    profile: bool = False
    save_states: bool = True
    plots: bool = True
    log_every: int = 100
    compact_capacity: int = 128
    reuse_pcg_buffer: bool = True
    source_storage: str = "list"
    halo_mode: str = "coarse"
    pcg_mode: str = "fused"
    hydrostatic: str = "compressible"  # Cell-centered hydrostatic equilibrium
    save_comparison_data: bool = True
    comparison_interval_days: float = 365.0
    comparison_output_file: str = "taichi_comparison_data_3d.npz"
    mass_rtol: float = 1e-10
    mass_atol_kg: float = 1e-3
    bounds_tol: float = 1e-6
    fail_on_bounds: bool = True


@ti.kernel
def copy_compact_arrays(
    old: ti.types.ndarray(dtype=ti.f64, ndim=2),
    old_ids: ti.types.ndarray(dtype=ti.i32, ndim=1),
    new: ti.types.ndarray(dtype=ti.f64, ndim=2),
    new_ids: ti.types.ndarray(dtype=ti.i32, ndim=1),
    count: int,
    block_cells: int,
):
    for c, index in ti.ndrange(4, count * block_cells):
        new[c, index] = old[c, index]
    for i in range(count):
        new_ids[i] = old_ids[i]


@ti.data_oriented
class CO2Simulator3D:

    def __init__(self, cfg: SimConfig, geo_data: dict):
        if cfg.hydrostatic != "compressible":
            raise ValueError("Only compressible hydrostatic initialization is supported")
        self.cfg = cfg
        self.Nx = cfg.Nx
        self.Ny = cfg.Ny
        self.Nz = cfg.Nz
        self.dx = cfg.dx
        self.dy = cfg.dy
        self.dz = cfg.dz
        self.mu_w = cfg.mu_w
        self.mu_c = cfg.mu_c
        self.rho_w = cfg.rho_w
        self.rho_c = cfg.rho_c
        self.rho_c_surface = cfg.rho_c_surface
        self.c_w = cfg.c_w
        self.c_c = cfg.c_c
        self.p_ref = cfg.p_ref
        self.S_wirr = cfg.S_wirr
        self.S_cr_drain = cfg.S_cr_drain
        self.S_cr_imb = cfg.S_cr_imb
        self.n_w = cfg.n_w
        self.n_c_drain = cfg.n_c_drain
        self.n_c_imb = cfg.n_c_imb
        # Accurate unit conversions:
        # permeability: mD
        # viscosity: cP
        # pressure: bar
        # length: m
        # time: day

        self.DARCY_CONST = 0.00852701702442624

        # Standard gravity, converted from Pa to bar
        self.G_BAR = 9.80665e-5
        shape_3d = (self.Nx, self.Ny, self.Nz)
        self.P = ti.field(dtype=FLOAT_TYPE, shape=shape_3d)
        self.P_old = ti.field(dtype=FLOAT_TYPE, shape=shape_3d)
        self.compact = cfg.storage == "compact"
        self.sparse = self.compact
        if cfg.storage not in ("dense", "compact"):
            raise ValueError("storage must be dense or compact")
        self.block_size = int(cfg.block_size)
        self.block_cells = self.block_size**3
        self.block_shape = tuple(((n + self.block_size - 1) // self.block_size for n in shape_3d))
        self.possible_blocks = int(np.prod(self.block_shape))
        self.capacity = (
            min(max(1, int(cfg.compact_capacity)), self.possible_blocks) if self.compact else 1
        )
        self.growth_events = []
        self.current_day = 0.0
        self._packed = ti.ndarray(
            dtype=ti.f64, shape=(4, self.capacity * self.block_cells if self.compact else 1)
        )
        self._active_ids = ti.ndarray(dtype=ti.i32, shape=self.capacity)
        if self.compact:
            self.block_map = ti.field(ti.i32, shape=self.block_shape)
            self.support = ti.field(ti.i32, shape=self.block_shape)
            self.frontier = ti.field(ti.i32, shape=self.block_shape)
            self.source_blocks = ti.field(ti.i32, shape=self.block_shape)
            self.active_count = ti.field(ti.i32, shape=())
            self.S = self.S_new = self.S_max = None
            self.theta = None  # channel 3 of packed array; no dense theta allocated
        else:
            self.S = ti.field(dtype=FLOAT_TYPE, shape=shape_3d)
            self.S_new = ti.field(dtype=FLOAT_TYPE, shape=shape_3d)
            self.S_max = ti.field(dtype=FLOAT_TYPE, shape=shape_3d)
            self.theta = ti.field(dtype=FLOAT_TYPE, shape=shape_3d)
        self.phase_seconds = {
            name: 0.0
            for name in ("pressure_setup", "pressure_solve", "cfl", "activation", "transport")
        }
        self.last_pressure_reason = "not_started"
        self.last_pressure_residual_sq = float("nan")
        self.activity_records = []
        self.summary = {}
        self.r = ti.field(dtype=FLOAT_TYPE, shape=shape_3d)
        self.z = ti.field(dtype=FLOAT_TYPE, shape=shape_3d)
        self.p = ti.field(dtype=FLOAT_TYPE, shape=shape_3d)
        self.Ap = self.z if cfg.reuse_pcg_buffer else ti.field(dtype=FLOAT_TYPE, shape=shape_3d)
        self.max_v = ti.field(dtype=FLOAT_TYPE, shape=())
        self.boundary_co2_mass_kg = ti.field(dtype=FLOAT_TYPE, shape=())
        self.phi = ti.field(dtype=FLOAT_TYPE, shape=shape_3d)
        self.K_x = ti.field(dtype=FLOAT_TYPE, shape=shape_3d)
        self.K_y = ti.field(dtype=FLOAT_TYPE, shape=shape_3d)
        self.K_z = ti.field(dtype=FLOAT_TYPE, shape=shape_3d)
        if cfg.source_storage not in ("dense", "list") or cfg.halo_mode not in ("coarse", "tight"):
            raise ValueError("source_storage must be dense/list; halo_mode must be coarse/tight")
        self.dense_source = cfg.source_storage == "dense"
        self.tight_halo = self.compact and cfg.halo_mode == "tight"
        self.q = ti.field(dtype=FLOAT_TYPE, shape=shape_3d) if self.dense_source else None
        if any(w.tons_per_year < 0.0 for w in cfg.wells):
            raise ValueError("This injection-only solver does not support negative well rates")
        self.well_geometry = tuple(((w.i, w.j, w.start_k, w.end_k) for w in cfg.wells))
        for i, j, ks, ke in self.well_geometry:
            if not (0 <= i < self.Nx and 0 <= j < self.Ny and (0 <= ks <= ke < self.Nz)):
                raise ValueError("Well completion is outside the physical grid")
        self.well_rates = ti.field(FLOAT_TYPE, shape=max(1, len(self.well_geometry)))
        self.wells_open = ti.field(ti.i32, shape=())
        self.frontier_epoch = 1
        if self.tight_halo:
            self.support_bounds = ti.Vector.field(6, ti.i32, shape=self.block_shape)
            self.capacity_error = ti.field(ti.i32, shape=())
        self.T_x = ti.field(dtype=FLOAT_TYPE, shape=shape_3d)
        self.T_y = ti.field(dtype=FLOAT_TYPE, shape=shape_3d)
        self.T_z = ti.field(dtype=FLOAT_TYPE, shape=shape_3d)
        self.G_z = ti.field(dtype=FLOAT_TYPE, shape=shape_3d)
        self.phi.from_numpy(geo_data["poro"])
        self.K_x.from_numpy(geo_data["kx"])
        self.K_y.from_numpy(geo_data["ky"])
        self.K_z.from_numpy(geo_data["kz"])
        self.S_history = []

    def get_slice_y(self):
        if self.cfg.wells:
            return self.cfg.wells[0].j
        return self.Ny // 2

    @ti.func
    def get_b_w(self, P: FLOAT_TYPE) -> FLOAT_TYPE:
        return ti.exp(self.c_w * (P - self.p_ref))

    @ti.func
    def get_b_c(self, P: FLOAT_TYPE) -> FLOAT_TYPE:
        return ti.exp(self.c_c * (P - self.p_ref))

    @ti.func
    def kr_w(self, s_c):
        s_w = 1.0 - s_c
        s_we = (s_w - self.S_wirr) / (1.0 - self.S_wirr + 1e-06)
        s_we = ti.max(0.0, ti.min(1.0, s_we))
        return s_we**self.n_w

    @ti.func
    def kr_c(self, s_c, s_c_max):
        s_ce_drain = (s_c - self.S_cr_drain) / (1.0 - self.S_wirr - self.S_cr_drain + 1e-06)
        s_ce_drain = ti.max(0.0, ti.min(1.0, s_ce_drain))
        kr_drain = s_ce_drain**self.n_c_drain
        res = kr_drain
        if s_c < s_c_max - 1e-05 and s_c_max > self.S_cr_drain:
            s_c_max_possible = 1.0 - self.S_wirr
            C_land = 1.0 / self.S_cr_imb - 1.0 / s_c_max_possible
            s_gt = s_c_max / (1.0 + C_land * s_c_max)
            s_ce_max = (s_c_max - self.S_cr_drain) / (1.0 - self.S_wirr - self.S_cr_drain + 1e-06)
            s_ce_max = ti.max(0.0, ti.min(1.0, s_ce_max))
            kr_max = s_ce_max**self.n_c_drain
            s_ce_imb = (s_c - s_gt) / (s_c_max - s_gt + 1e-06)
            s_ce_imb = ti.max(0.0, ti.min(1.0, s_ce_imb))
            kr_imb = kr_max * s_ce_imb**self.n_c_imb
            res = kr_imb
        return res

    @ti.kernel
    def _kernel_init_pressure_and_sources(
        self,
        P_top: float,
    ):
        for i, j, k in self.P:
            # Compressible hydrostatic equilibrium at cell centers.
            depth_m = (k + 0.5) * self.dz
            hydro_arg = ti.exp(-self.c_w*(P_top-self.p_ref)) - self.c_w*self.rho_w*self.G_BAR*depth_m
            self.P[i,j,k] = self.p_ref - ti.log(hydro_arg)/self.c_w
            self.P_old[i, j, k] = self.P[i, j, k]
            if ti.static(self.dense_source):
                self.q[i, j, k] = 0.0


    def setup_wells(self, wells: list[WellConfig]):
        geometry = tuple(((w.i, w.j, w.start_k, w.end_k) for w in wells))
        if geometry != self.well_geometry:
            raise ValueError(
                "Well geometry must match cfg.wells; create a new simulator to change completions"
            )
        # Setup means replace the previous well schedule, not accumulate it.
        # This also prevents accidental double injection on repeated setup_wells().
        self.well_rates.fill(0.0)
        self.wells_open[None] = 0
        if self.dense_source:
            self.q.fill(0.0)
        if self.compact:
            self.source_blocks.fill(0)
        for index, w in enumerate(wells):
            if w.tons_per_year < 0.0:
                raise ValueError("Negative well rates require a separate production model")
            mass_per_day = w.tons_per_year * 1000.0 / 365.0
            underground_ref_vol_3d = mass_per_day / self.rho_c
            num_grids = w.end_k - w.start_k + 1
            vol_per_grid = underground_ref_vol_3d / num_grids
            print(f"\nWell at X={w.i}, Y={w.j}, Z={w.start_k}to{w.end_k}:")
            print(f"  -> Target Mass Rate: {w.tons_per_year} tons/yr")
            print(f"  -> Underground Vol (rho={self.rho_c}): {underground_ref_vol_3d:.2f} m^3/day")
            self._kernel_apply_well_rate(index, w.i, w.j, w.start_k, w.end_k, vol_per_grid)

    @ti.kernel
    def _kernel_apply_well_rate(
        self,
        well_index: int,
        i: int,
        j: int,
        start_k: int,
        end_k: int,
        rate: float,
    ):
        for once in range(1):
            self.well_rates[well_index] = rate
            self.wells_open[None] = 1
        for k in range(start_k, end_k + 1):
            if ti.static(self.dense_source):
                self.q[i, j, k] += rate
            if ti.static(self.compact):
                ti.atomic_or(
                    self.source_blocks[
                        i // self.block_size, j // self.block_size, k // self.block_size
                    ],
                    1,
                )


    @ti.kernel
    def _kernelshut_in_wells(
        self,
    ):
        if ti.static(self.dense_source):
            for i, j, k in self.q:
                self.q[i, j, k] = 0.0
        for w in self.well_rates:
            self.well_rates[w] = 0.0
        for once in range(1):
            self.wells_open[None] = 0
        if ti.static(self.compact):
            for I in ti.grouped(self.source_blocks):
                self.source_blocks[I] = 0


    @ti.kernel
    def _kernelcompute_transmissibility(
        self,
        packed: ti.types.ndarray(dtype=ti.f64, ndim=2),
    ):
        for i, j, k in self.P:
            P_C = self.P[i, j, k]
            if i < self.Nx - 1:
                P_R = self.P[i + 1, j, k]
                dP_x = P_R - P_C
                upwind_S_x = (
                    self._read_state(packed, 0, i, j, k)
                    if dP_x < 0
                    else self._read_state(packed, 0, i + 1, j, k)
                )
                upwind_S_max_x = (
                    self._read_state(packed, 2, i, j, k)
                    if dP_x < 0
                    else self._read_state(packed, 2, i + 1, j, k)
                )
                P_avg_x = 0.5 * (P_C + P_R)
                lam_t_x = (
                    self.kr_w(upwind_S_x) / self.mu_w
                    + self.kr_c(upwind_S_x, upwind_S_max_x) / self.mu_c
                )
                K_face_x = (
                    2.0
                    * self.K_x[i, j, k]
                    * self.K_x[i + 1, j, k]
                    / (self.K_x[i, j, k] + self.K_x[i + 1, j, k] + 1e-06)
                )
                self.T_x[i, j, k] = self.DARCY_CONST * (K_face_x * lam_t_x) / (self.dx * self.dx)
            else:
                self.T_x[i, j, k] = 0.0
            if j < self.Ny - 1:
                P_F = self.P[i, j + 1, k]
                dP_y = P_F - P_C
                upwind_S_y = (
                    self._read_state(packed, 0, i, j, k)
                    if dP_y < 0
                    else self._read_state(packed, 0, i, j + 1, k)
                )
                upwind_S_max_y = (
                    self._read_state(packed, 2, i, j, k)
                    if dP_y < 0
                    else self._read_state(packed, 2, i, j + 1, k)
                )
                P_avg_y = 0.5 * (P_C + P_F)
                lam_t_y = (
                    self.kr_w(upwind_S_y) / self.mu_w
                    + self.kr_c(upwind_S_y, upwind_S_max_y) / self.mu_c
                )
                K_face_y = (
                    2.0
                    * self.K_y[i, j, k]
                    * self.K_y[i, j + 1, k]
                    / (self.K_y[i, j, k] + self.K_y[i, j + 1, k] + 1e-06)
                )
                self.T_y[i, j, k] = self.DARCY_CONST * (K_face_y * lam_t_y) / (self.dy * self.dy)
            else:
                self.T_y[i, j, k] = 0.0
            if k < self.Nz - 1:
                P_B = self.P[i, j, k + 1]
                P_avg_z = 0.5 * (P_C + P_B)
                b_w_z = self.get_b_w(P_avg_z)
                b_c_z = self.get_b_c(P_avg_z)
                rho_w_actual = self.rho_w * b_w_z
                rho_c_actual = self.rho_c * b_c_z
                Phi_diff_w = P_B - P_C - rho_w_actual * self.G_BAR * self.dz
                upwind_S_w = (
                    self._read_state(packed, 0, i, j, k)
                    if Phi_diff_w < 0
                    else self._read_state(packed, 0, i, j, k + 1)
                )
                lam_w = self.kr_w(upwind_S_w) / self.mu_w
                Phi_diff_c = P_B - P_C - rho_c_actual * self.G_BAR * self.dz
                upwind_S_c = (
                    self._read_state(packed, 0, i, j, k)
                    if Phi_diff_c < 0
                    else self._read_state(packed, 0, i, j, k + 1)
                )
                upwind_S_max_c = (
                    self._read_state(packed, 2, i, j, k)
                    if Phi_diff_c < 0
                    else self._read_state(packed, 2, i, j, k + 1)
                )
                lam_c = self.kr_c(upwind_S_c, upwind_S_max_c) / self.mu_c
                K_face_z = (
                    2.0
                    * self.K_z[i, j, k]
                    * self.K_z[i, j, k + 1]
                    / (self.K_z[i, j, k] + self.K_z[i, j, k + 1] + 1e-06)
                )
                self.T_z[i, j, k] = (
                    self.DARCY_CONST
                    * (K_face_z * (lam_w + lam_c))
                    / (self.dz * self.dz)
                )
                self.G_z[i, j, k] = (
                    self.DARCY_CONST
                    * K_face_z
                    * (lam_w * rho_w_actual + lam_c * rho_c_actual)
                    * self.G_BAR
                    / self.dz
                )
            else:
                self.T_z[i, j, k] = 0.0
                self.G_z[i, j, k] = 0.0


    @ti.kernel
    def _kernelcg_init(
        self,
        packed: ti.types.ndarray(dtype=ti.f64, ndim=2),
    ):
        for i, j, k in self.P:
            if i == 0 or i == self.Nx - 1 or j == 0 or (j == self.Ny - 1):
                self.r[i, j, k] = 0.0
                self.z[i, j, k] = 0.0
                self.p[i, j, k] = 0.0
            else:
                T_R = self.T_x[i, j, k]
                T_L = self.T_x[i - 1, j, k]
                T_F = self.T_y[i, j, k]
                T_Bck = self.T_y[i, j - 1, k]
                T_Btm = self.T_z[i, j, k]
                T_T = self.T_z[i, j, k - 1] if k > 0 else 0.0
                C_t = self.c_w * (
                    1.0 - self._read_state(packed, 0, i, j, k)
                ) + self.c_c * self._read_state(packed, 0, i, j, k)
                V_acc = self.phi[i, j, k] * C_t / self.cfg.pressure_dt
                sum_T = T_L + T_R + T_F + T_Bck + T_Btm + T_T + V_acc
                if sum_T > 1e-06:
                    G_Btm = self.G_z[i, j, k]
                    G_T = self.G_z[i, j, k - 1] if k > 0 else 0.0
                    q_src = self._source_rate(i, j, k) / (self.dx * self.dy * self.dz)
                    q_actual = q_src / self.get_b_c(self.P_old[i, j, k])
                    b_val = q_actual + G_T - G_Btm + V_acc * self.P_old[i, j, k]
                    # Conservative inventory is never clipped. A positive
                    # volume discrepancy raises pressure at the following step.
                    b_val += (self.phi[i, j, k]
                              * ti.max(self._read_state(packed, 0, i, j, k) - 1.0, 0.0)
                              / self.cfg.pressure_dt)
                    Ax = sum_T * self.P[i, j, k] - (
                        T_L * self.P[i - 1, j, k]
                        + T_R * self.P[i + 1, j, k]
                        + T_Bck * self.P[i, j - 1, k]
                        + T_F * self.P[i, j + 1, k]
                        + T_Btm * (self.P[i, j, k + 1] if k + 1 < self.Nz else 0.0)
                        + T_T * (self.P[i, j, k - 1] if k > 0 else 0.0)
                    )
                    self.r[i, j, k] = b_val - Ax
                    self.z[i, j, k] = self.r[i, j, k] / sum_T
                    self.p[i, j, k] = self.z[i, j, k]
                else:
                    self.r[i, j, k] = 0.0
                    self.z[i, j, k] = 0.0
                    self.p[i, j, k] = 0.0


    @ti.kernel
    def _kernelcompute_Ap(
        self,
        packed: ti.types.ndarray(dtype=ti.f64, ndim=2),
    ):
        for i, j, k in self.P:
            if i == 0 or i == self.Nx - 1 or j == 0 or (j == self.Ny - 1):
                self.Ap[i, j, k] = 0.0
            else:
                T_R = self.T_x[i, j, k]
                T_L = self.T_x[i - 1, j, k]
                T_F = self.T_y[i, j, k]
                T_Bck = self.T_y[i, j - 1, k]
                T_Btm = self.T_z[i, j, k]
                T_T = self.T_z[i, j, k - 1] if k > 0 else 0.0
                C_t = self.c_w * (
                    1.0 - self._read_state(packed, 0, i, j, k)
                ) + self.c_c * self._read_state(packed, 0, i, j, k)
                sum_T = (
                    T_L
                    + T_R
                    + T_F
                    + T_Bck
                    + T_Btm
                    + T_T
                    + self.phi[i, j, k] * C_t / self.cfg.pressure_dt
                )
                if sum_T > 1e-06:
                    self.Ap[i, j, k] = sum_T * self.p[i, j, k] - (
                        T_L * self.p[i - 1, j, k]
                        + T_R * self.p[i + 1, j, k]
                        + T_Bck * self.p[i, j - 1, k]
                        + T_F * self.p[i, j + 1, k]
                        + T_Btm * (self.p[i, j, k + 1] if k + 1 < self.Nz else 0.0)
                        + T_T * (self.p[i, j, k - 1] if k > 0 else 0.0)
                    )
                else:
                    self.Ap[i, j, k] = 0.0


    @ti.kernel
    def _kernelapply_jacobi_preconditioner(
        self,
        packed: ti.types.ndarray(dtype=ti.f64, ndim=2),
    ):
        for i, j, k in self.r:
            if i == 0 or i == self.Nx - 1 or j == 0 or (j == self.Ny - 1):
                self.z[i, j, k] = 0.0
            else:
                T_R = self.T_x[i, j, k]
                T_L = self.T_x[i - 1, j, k]
                T_F = self.T_y[i, j, k]
                T_Bck = self.T_y[i, j - 1, k]
                T_Btm = self.T_z[i, j, k]
                T_T = self.T_z[i, j, k - 1] if k > 0 else 0.0
                C_t = self.c_w * (
                    1.0 - self._read_state(packed, 0, i, j, k)
                ) + self.c_c * self._read_state(packed, 0, i, j, k)
                sum_T = (
                    T_L
                    + T_R
                    + T_F
                    + T_Bck
                    + T_Btm
                    + T_T
                    + self.phi[i, j, k] * C_t / self.cfg.pressure_dt
                )
                if sum_T > 1e-06:
                    self.z[i, j, k] = self.r[i, j, k] / sum_T
                else:
                    self.z[i, j, k] = 0.0


    @ti.kernel
    def _kernelcompute_dot(
        self,
        vec1: ti.template(),
        vec2: ti.template(),
    ) -> FLOAT_TYPE:
        result = 0.0
        for I in ti.grouped(vec1):
            result += vec1[I] * vec2[I]
        return result


    @ti.kernel
    def _kernelcg_update_P_r(
        self,
        alpha: FLOAT_TYPE,
    ):
        for I in ti.grouped(self.P):
            self.P[I] += alpha * self.p[I]
            self.r[I] -= alpha * self.Ap[I]


    @ti.kernel
    def _kernelcg_update_p(
        self,
        beta: FLOAT_TYPE,
    ):
        for I in ti.grouped(self.p):
            self.p[I] = self.z[I] + beta * self.p[I]


    def solve_pressure_cg_separate(self, max_iters=200, tol=1e-05):
        self._kernelcg_init(self._packed)
        res_sq = float(self._kernelcompute_dot(self.r, self.r))
        self.last_pressure_residual_sq = res_sq
        if res_sq < 1e-12:
            self.last_pressure_reason = "converged_initial"
            return 0
        rz_old = float(self._kernelcompute_dot(self.r, self.z))
        for step in range(max_iters):
            self._kernelcompute_Ap(self._packed)
            pAp = float(self._kernelcompute_dot(self.p, self.Ap))
            if not np.isfinite(pAp) or not np.isfinite(rz_old):
                raise FloatingPointError("Non-finite PCG scalar")
            if pAp <= 0.0:
                raise FloatingPointError(f"Non-positive PCG curvature pAp={pAp:.3e}; residual_sq={res_sq:.3e}")
            alpha = rz_old / pAp
            self._kernelcg_update_P_r(alpha)
            res_sq = float(self._kernelcompute_dot(self.r, self.r))
            self.last_pressure_residual_sq = res_sq
            if not np.isfinite(res_sq):
                raise FloatingPointError("Non-finite pressure residual")
            if res_sq < tol:
                self.last_pressure_reason = "converged"
                return step + 1
            self._kernelapply_jacobi_preconditioner(self._packed)
            rz_new = float(self._kernelcompute_dot(self.r, self.z))
            self._kernelcg_update_p(rz_new / rz_old)
            rz_old = rz_new
        self.last_pressure_reason = "max_iters"
        return max_iters

    # ================== Mass-conserving CO2 finite-volume transport ==================
    @ti.func
    def co2_flux_h(self, pa, pb, sa, sb, ha, hb, ka, kb, cell_width):
        dp = pb - pa
        sup, hsup, pup = sb, hb, pb
        if dp < 0.0:
            sup, hsup, pup = sa, ha, pa
        kface = 2.0 * ka * kb / (ka + kb + 1e-6)
        return (-self.DARCY_CONST * kface * self.get_b_c(pup)
                * self.kr_c(sup, hsup) * dp / (self.mu_c * cell_width))

    @ti.func
    def co2_flux_v(self, pa, pb, sa, sb, ha, hb, ka, kb):
        rho_c = self.rho_c * 0.5 * (self.get_b_c(pa) + self.get_b_c(pb))
        dphi = pb - pa - rho_c * self.G_BAR * self.dz
        sup, hsup, pup = sb, hb, pb
        if dphi < 0.0:
            sup, hsup, pup = sa, ha, pa
        kface = 2.0 * ka * kb / (ka + kb + 1e-6)
        return (-self.DARCY_CONST * kface * self.get_b_c(pup)
                * self.kr_c(sup, hsup) * dphi / (self.mu_c * self.dz))

    @ti.func
    def co2_faces(self, packed: ti.template(), i, j, k):
        # All callers provide an interior x/y cell. Fixed-pressure side cells
        # retain their original (S=0) boundary treatment.
        pc = self.P[i, j, k]
        sc = self._read_state(packed, 0, i, j, k)
        hc = self._read_state(packed, 2, i, j, k)
        sr = self._read_state(packed, 0, i+1, j, k)
        hr = self._read_state(packed, 2, i+1, j, k)
        sl = self._read_state(packed, 0, i-1, j, k)
        hl = self._read_state(packed, 2, i-1, j, k)
        sf = self._read_state(packed, 0, i, j+1, k)
        hf = self._read_state(packed, 2, i, j+1, k)
        sb = self._read_state(packed, 0, i, j-1, k)
        hb = self._read_state(packed, 2, i, j-1, k)
        vr = self.co2_flux_h(pc, self.P[i+1,j,k], sc, sr, hc, hr,
                            self.K_x[i,j,k], self.K_x[i+1,j,k], self.dx)
        vl = self.co2_flux_h(self.P[i-1,j,k], pc, sl, sc, hl, hc,
                            self.K_x[i-1,j,k], self.K_x[i,j,k], self.dx)
        vf = self.co2_flux_h(pc, self.P[i,j+1,k], sc, sf, hc, hf,
                            self.K_y[i,j,k], self.K_y[i,j+1,k], self.dy)
        vb = self.co2_flux_h(self.P[i,j-1,k], pc, sb, sc, hb, hc,
                            self.K_y[i,j-1,k], self.K_y[i,j,k], self.dy)
        vd, vu = 0.0, 0.0
        if k < self.Nz - 1:
            sd = self._read_state(packed, 0, i, j, k+1)
            hd = self._read_state(packed, 2, i, j, k+1)
            vd = self.co2_flux_v(pc, self.P[i,j,k+1], sc, sd, hc, hd,
                                 self.K_z[i,j,k], self.K_z[i,j,k+1])
        if k > 0:
            su = self._read_state(packed, 0, i, j, k-1)
            hu = self._read_state(packed, 2, i, j, k-1)
            vu = self.co2_flux_v(self.P[i,j,k-1], pc, su, sc, hu, hc,
                                 self.K_z[i,j,k-1], self.K_z[i,j,k])
        return vr, vl, vf, vb, vd, vu

    @ti.func
    def _outflow_rate_cell(self, packed: ti.template(), i, j, k):
        rate = 0.0
        if (i > 0 and i < self.Nx-1 and j > 0 and j < self.Ny-1 and k < self.Nz):
            sc = self._read_state(packed, 0, i, j, k)
            if sc > 1e-12:
                vr,vl,vf,vb,vd,vu = self.co2_faces(packed, i,j,k)
                outgoing = ((ti.max(vr,0.0)+ti.max(-vl,0.0))/self.dx
                            +(ti.max(vf,0.0)+ti.max(-vb,0.0))/self.dy
                            +(ti.max(vd,0.0)+ti.max(-vu,0.0))/self.dz)
                # Injection-only: no cell-local production sink contribution.
                rate = outgoing / (self.phi[i,j,k]*self.get_b_c(self.P[i,j,k])*sc)
        return rate

    @ti.kernel
    def _kernel_find_max_velocity(
        self, packed: ti.types.ndarray(dtype=ti.f64, ndim=2),
        active_ids: ti.types.ndarray(dtype=ti.i32, ndim=1),
    ):
        self.max_v[None] = 0.0
        if ti.static(self.compact):
            for index in range(self.active_count[None] * self.block_cells):
                i,j,k = self._cell_from_index(active_ids, index)
                if i < self.Nx and j < self.Ny and k < self.Nz:
                    ti.atomic_max(self.max_v[None], self._outflow_rate_cell(packed,i,j,k))
        else:
            for i,j,k in self.P:
                ti.atomic_max(self.max_v[None], self._outflow_rate_cell(packed,i,j,k))


    @ti.func
    def _read_theta(self, packed: ti.template(), i, j, k):
        value = 1.0
        if ti.static(self.compact):
            slot, index = self._state_index(i, j, k)
            if slot >= 0:
                value = packed[3,index]
        else:
            value = self.theta[i,j,k]
        return value


    @ti.func
    def _limiter_for_cell(self, packed: ti.template(), i,j,k,dt):
        theta = 1.0
        if (i > 0 and i < self.Nx-1 and j > 0 and j < self.Ny-1 and k < self.Nz):
            vr,vl,vf,vb,vd,vu = self.co2_faces(packed,i,j,k)
            incoming = ((ti.max(-vr,0.0)+ti.max(vl,0.0))/self.dx
                        +(ti.max(-vf,0.0)+ti.max(vb,0.0))/self.dy
                        +(ti.max(-vd,0.0)+ti.max(vu,0.0))/self.dz)
            outgoing = ((ti.max(vr,0.0)+ti.max(-vl,0.0))/self.dx
                        +(ti.max(vf,0.0)+ti.max(-vb,0.0))/self.dy
                        +(ti.max(vd,0.0)+ti.max(-vu,0.0))/self.dz)
            qref = self._source_rate(i,j,k)/(self.dx*self.dy*self.dz)
            capacity = (self.phi[i,j,k]*self.get_b_c(self.P[i,j,k])
                        *(1.0-self._read_state(packed,0,i,j,k))/dt)
            if incoming > 1e-300:
                theta = ti.max(0.0,ti.min(1.0,(capacity+outgoing-qref)/incoming))
        return theta

    @ti.kernel
    def _kernel_compute_inflow_limiter(
        self, packed: ti.types.ndarray(dtype=ti.f64, ndim=2),
        active_ids: ti.types.ndarray(dtype=ti.i32, ndim=1), dt: FLOAT_TYPE,
    ):
        if ti.static(self.compact):
            for index in range(self.active_count[None] * self.block_cells):
                i,j,k = self._cell_from_index(active_ids,index)
                if i < self.Nx and j < self.Ny and k < self.Nz:
                    packed[3, index] = self._limiter_for_cell(packed, i, j, k, dt)
        else:
            for i, j, k in self.P:
                self.theta[i, j, k] = self._limiter_for_cell(packed, i, j, k, dt)


    @ti.func
    def _limited(self, flux, tminus, tplus):
        return flux * (tplus if flux > 0.0 else tminus)

    @ti.kernel
    def _kernel_rescale_s_for_pressure(
        self, packed: ti.types.ndarray(dtype=ti.f64, ndim=2),
        active_ids: ti.types.ndarray(dtype=ti.i32, ndim=1),
    ):
        if ti.static(self.compact):
            for index in range(self.active_count[None]*self.block_cells):
                i,j,k = self._cell_from_index(active_ids,index)
                if i < self.Nx and j < self.Ny and k < self.Nz:
                    if packed[0, index] != 0.0:
                        packed[0, index] *= ti.exp(
                            self.c_c * (self.P_old[i, j, k] - self.P[i, j, k])
                        )
        else:
            for i,j,k in self.P:
                if self.S[i, j, k] != 0.0:
                    self.S[i, j, k] *= ti.exp(
                        self.c_c * (self.P_old[i, j, k] - self.P[i, j, k])
                    )


    @ti.kernel
    def _kernelstep_saturation(
        self,
        packed: ti.types.ndarray(dtype=ti.f64, ndim=2),
        active_ids: ti.types.ndarray(dtype=ti.i32, ndim=1),
        current_dt: FLOAT_TYPE,
    ):
        if ti.static(self.compact):
            for index in range(self.active_count[None] * self.block_cells):
                i, j, k = self._cell_from_index(active_ids, index)
                self._step_cell(packed, i, j, k, current_dt, index)
        else:
            for i, j, k in self.P:
                self._step_cell(packed, i, j, k, current_dt, -1)


    @ti.kernel
    def _kernelupdate_S(
        self,
        packed: ti.types.ndarray(dtype=ti.f64, ndim=2),
    ):
        if ti.static(self.compact):
            for index in range(self.active_count[None] * self.block_cells):
                packed[0, index] = packed[1, index]
                packed[2, index] = ti.max(packed[2, index], ti.min(packed[0, index], 1.0))
        else:
            for i, j, k in self.P:
                self._write_state(packed, 0, i, j, k, self._read_state(packed, 1, i, j, k))
                self._write_state(
                    packed,
                    2,
                    i,
                    j,
                    k,
                    ti.max(
                        self._read_state(packed, 2, i, j, k), ti.min(self._read_state(packed, 0, i, j, k), 1.0)
                    ),
                )


    @ti.kernel
    def _kernelcalc_accumulated_mass(
        self,
        packed: ti.types.ndarray(dtype=ti.f64, ndim=2),
        active_ids: ti.types.ndarray(dtype=ti.i32, ndim=1),
    ) -> FLOAT_TYPE:
        total_mass = 0.0
        if ti.static(self.compact):
            for index in range(self.active_count[None] * self.block_cells):
                i, j, k = self._cell_from_index(active_ids, index)
                if i < self.Nx and j < self.Ny and (k < self.Nz):
                    sc = packed[0, index]
                    if sc != 0.0:
                        pore_vol = self.dx * self.dy * self.dz * self.phi[i, j, k]
                        current_rho_c = self.rho_c * self.get_b_c(self.P[i, j, k])
                        total_mass += pore_vol * sc * current_rho_c
        else:
            for i, j, k in self.P:
                if i < self.Nx and j < self.Ny and (k < self.Nz):
                    sc = self.S[i, j, k]
                    if sc != 0.0:
                        pore_vol = self.dx * self.dy * self.dz * self.phi[i, j, k]
                        current_rho_c = self.rho_c * self.get_b_c(self.P[i, j, k])
                        total_mass += pore_vol * sc * current_rho_c
        return total_mass


    def check_mass_balance(self, injected_kg=None, day=None):
        """Compute the mass residual using the integrated boundary face fluxes."""
        if injected_kg is None:
            if self.summary and "mass_budget" in self.summary:
                injected_kg = self.summary["mass_budget"]["injected_co2_kg"]
            else:
                raise ValueError("Supply injected_kg before run() has completed")
        if day is None:
            day = self.cfg.total_days
        budget = self.mass_budget(float(injected_kg), float(day))
        print("\n====== CO2 MASS CONSERVATION ======")
        for label, key in (
            ("Injected CO2", "injected_co2_kg"),
            ("Stored CO2", "stored_co2_kg"),
            ("Boundary net out CO2", "boundary_net_out_co2_kg"),
            ("Mass residual", "mass_residual_kg"),
            ("Relative error", "mass_relative_error"),
            ("Saturation min", "saturation_min"),
            ("Saturation max", "saturation_max"),
        ):
            print(f"{label:23s}: {budget[key]:.12e}")
        return budget

    def save_saturation_snapshot(self, filename_suffix: str, title_suffix: str):
        """Core modification: Supports saving custom multiple X and Y cross-sectional CO2 saturation 2D slice plots."""
        s_np_3d = self.saturation_numpy()
        y_slices = self.cfg.plot_y_slices if self.cfg.plot_y_slices else [self.get_slice_y()]
        x_slices = self.cfg.plot_x_slices if self.cfg.plot_x_slices else []
        for y_idx in y_slices:
            if not 0 <= y_idx < self.Ny:
                continue
            s_slice = s_np_3d[:, y_idx, :].T
            extent_args = [0, self.Nx * self.dx, self.Nz * self.dz, 0]
            fig, ax = plt.subplots(figsize=(8, 6))
            im = ax.imshow(s_slice, cmap="jet", vmin=0, vmax=1.0, extent=extent_args)
            fig.colorbar(im, ax=ax, label="CO2 Saturation (Fraction)")
            ax.set_title(f"CO2 Saturation - {title_suffix} (Y-Slice={y_idx})")
            ax.set_xlabel("X Distance (m)")
            ax.set_ylabel("Depth Z (m)")
            for w in self.cfg.wells:
                if abs(w.j - y_idx) <= max(1, self.Ny // 10):
                    ax.plot(
                        w.i * self.dx,
                        (w.start_k + w.end_k) / 2 * self.dz,
                        "wo",
                        markeredgecolor="k",
                        markersize=8,
                    )
            plt.tight_layout()
            filename = f"co2_sat_{filename_suffix}_Y{y_idx}.png"
            plt.savefig(filename, dpi=300)
            plt.close(fig)
            print(f"-> Snapshot Saved: {filename}")
        for x_idx in x_slices:
            if not 0 <= x_idx < self.Nx:
                continue
            s_slice = s_np_3d[x_idx, :, :].T
            extent_args = [0, self.Ny * self.dy, self.Nz * self.dz, 0]
            fig, ax = plt.subplots(figsize=(8, 6))
            im = ax.imshow(s_slice, cmap="jet", vmin=0, vmax=1.0, extent=extent_args)
            fig.colorbar(im, ax=ax, label="CO2 Saturation (Fraction)")
            ax.set_title(f"CO2 Saturation - {title_suffix} (X-Slice={x_idx})")
            ax.set_xlabel("Y Distance (m)")
            ax.set_ylabel("Depth Z (m)")
            for w in self.cfg.wells:
                if abs(w.i - x_idx) <= max(1, self.Nx // 10):
                    ax.plot(
                        w.j * self.dy,
                        (w.start_k + w.end_k) / 2 * self.dz,
                        "wo",
                        markeredgecolor="k",
                        markersize=8,
                    )
            plt.tight_layout()
            filename = f"co2_sat_{filename_suffix}_X{x_idx}.png"
            plt.savefig(filename, dpi=300)
            plt.close(fig)
            print(f"-> Snapshot Saved: {filename}")

    def plot_geology(self):
        print("\n====== Generating 2D Geology Slice (Dynamic Mid-Y) ======")
        slice_y = self.get_slice_y()
        phi_slice = self.phi.to_numpy()[:, slice_y, :].T
        kx_slice = self.K_x.to_numpy()[:, slice_y, :].T
        ky_slice = self.K_y.to_numpy()[:, slice_y, :].T
        kz_slice = self.K_z.to_numpy()[:, slice_y, :].T
        log_kx = np.log10(kx_slice + 1e-06)
        log_ky = np.log10(ky_slice + 1e-06)
        log_kz = np.log10(kz_slice + 1e-06)
        fig, axes = plt.subplots(1, 4, figsize=(24, 5))
        extent_args = [0, self.Nx * self.dx, self.Nz * self.dz, 0]
        im0 = axes[0].imshow(phi_slice, cmap="YlOrBr", extent=extent_args)
        plt.colorbar(im0, ax=axes[0], label="Porosity (Fraction)")
        axes[0].set_title(f"Porosity Field (Y-Slice={slice_y})")
        axes[0].set_ylabel("Depth from Surface (m)")
        im1 = axes[1].imshow(log_kx, cmap="jet", extent=extent_args)
        plt.colorbar(im1, ax=axes[1], label="Log10 Kx (mD)")
        axes[1].set_title(f"Horizontal Perm. Kx (Y-Slice={slice_y})")
        im2 = axes[2].imshow(log_ky, cmap="jet", extent=extent_args)
        plt.colorbar(im2, ax=axes[2], label="Log10 Ky (mD)")
        axes[2].set_title(f"Horizontal Perm. Ky (Y-Slice={slice_y})")
        im3 = axes[3].imshow(log_kz, cmap="jet", extent=extent_args)
        plt.colorbar(im3, ax=axes[3], label="Log10 Kz (mD)")
        axes[3].set_title(f"Vertical Perm. Kz (Y-Slice={slice_y})")
        for ax in axes:
            ax.set_xlabel("Horizontal Distance (m)")
            for idx, w in enumerate(self.cfg.wells):
                if abs(w.j - slice_y) <= max(1, self.Ny // 10):
                    well_x = w.i * self.dx
                    well_z_start = w.start_k * self.dz
                    well_z_end = w.end_k * self.dz
                    line_color = "white" if w.tons_per_year > 0 else "black"
                    label_name = (
                        f"Inj Well {idx + 1}" if w.tons_per_year > 0 else f"Prod Well {idx + 1}"
                    )
                    ax.plot(
                        [well_x, well_x],
                        [well_z_start, well_z_end],
                        color=line_color,
                        linewidth=4,
                        solid_capstyle="round",
                        label=label_name,
                    )
        if self.cfg.wells:
            axes[0].legend(loc="lower left")
        plt.tight_layout()
        plt.savefig("co2_pcg_geology_2d_slice.png", dpi=300)
        plt.close()
        print("-> Saved: co2_pcg_geology_2d_slice.png")

    def plot_3d_orthogonal_slices(self):
        print("\n====== Generating 3D Orthogonal Porosity Slices ======")
        mid_x = self.Nx // 2
        mid_y = self.get_slice_y()
        mid_z = self.Nz // 2
        phi_np = self.phi.to_numpy()
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        im0 = axes[0].imshow(
            phi_np[:, :, mid_z].T,
            cmap="YlOrBr",
            origin="lower",
            extent=[0, self.Nx * self.dx, 0, self.Ny * self.dy],
        )
        axes[0].set_title(f"XY Plane (Top-Down View) at Depth {mid_z * self.dz}m")
        axes[0].set_xlabel("X Distance (m)")
        axes[0].set_ylabel("Y Distance (m)")
        fig.colorbar(im0, ax=axes[0], label="Porosity")
        im1 = axes[1].imshow(
            phi_np[:, mid_y, :].T,
            cmap="YlOrBr",
            extent=[0, self.Nx * self.dx, self.Nz * self.dz, 0],
        )
        axes[1].set_title(f"XZ Plane (Side View) at Y={mid_y * self.dy}m")
        axes[1].set_xlabel("X Distance (m)")
        axes[1].set_ylabel("Depth (m)")
        fig.colorbar(im1, ax=axes[1], label="Porosity")
        im2 = axes[2].imshow(
            phi_np[mid_x, :, :].T,
            cmap="YlOrBr",
            extent=[0, self.Ny * self.dy, self.Nz * self.dz, 0],
        )
        axes[2].set_title(f"YZ Plane (Front View) at X={mid_x * self.dx}m")
        axes[2].set_xlabel("Y Distance (m)")
        axes[2].set_ylabel("Depth (m)")
        fig.colorbar(im2, ax=axes[2], label="Porosity")
        plt.tight_layout()
        plt.savefig("co2_3d_porosity_orthogonal.png", dpi=300)
        plt.close()
        print("-> Saved: co2_3d_porosity_orthogonal.png")

    def plot_3d_porosity_volume(self):
        try:
            import pyvista as pv
        except ImportError:
            print(
                "⚠️ PyVista not detected, interactive 3D rendering skipped.\nIf you need interactive 3D, please run 'pip install pyvista' in the terminal."
            )
            return
        print("\n====== Generating 3D Volumetric Porosity Plot (Interactive) ======")
        phi_np = self.phi.to_numpy()
        grid = pv.ImageData()
        grid.dimensions = np.array([self.Nx, self.Ny, self.Nz]) + 1
        grid.spacing = (self.dx, self.dy, self.dz)
        grid.origin = (0, 0, 0)
        grid.cell_data["Porosity"] = phi_np.flatten(order="F")
        plotter = pv.Plotter(title="3D Transparent Porosity Field")
        plotter.add_volume(
            grid, scalars="Porosity", cmap="YlOrBr", opacity="linear", show_scalar_bar=True
        )
        plotter.add_bounding_box(color="black", line_width=2)
        plotter.add_axes()
        for idx, w in enumerate(self.cfg.wells):
            if w.tons_per_year > 0:
                well_x = w.i * self.dx + self.dx / 2
                well_y = w.j * self.dy + self.dy / 2
                well_z_center = (w.start_k + w.end_k) / 2 * self.dz
                well_height = (w.end_k - w.start_k) * self.dz
                cylinder = pv.Cylinder(
                    center=(well_x, well_y, well_z_center),
                    direction=(0, 0, 1),
                    radius=max(self.dx, self.dy) * 2,
                    height=well_height,
                )
                plotter.add_mesh(cylinder, color="red", label=f"Inj Well {idx + 1}")
        print(
            "-> PyVista window opened! You can freely rotate and zoom the 3D view using the mouse."
        )
        plotter.show()

    def visualize(self):
        """Generate and save final 2D slice plots of pressure and saturation at the end of the simulation."""
        print("\n====== Generating Final Plot Outputs (Dynamic Mid-Y) ======")
        self.save_saturation_snapshot("final_state", f"Day {self.cfg.total_days} (Final State)")
        slice_y = self.get_slice_y()
        p_np = self.P.to_numpy()[:, slice_y, :].T
        extent_args = [0, self.Nx * self.dx, self.Nz * self.dz, 0]
        fig2, ax2 = plt.subplots(figsize=(8, 6))
        im2 = ax2.imshow(p_np, cmap="viridis", extent=extent_args)
        fig2.colorbar(im2, ax=ax2, label="Pressure (bar)")
        ax2.set_title(f"Pressure Field - Day {self.cfg.total_days} (Slice Y={slice_y})")
        ax2.set_xlabel("Distance (m)")
        ax2.set_ylabel("Depth (m)")
        for w in self.cfg.wells:
            if abs(w.j - slice_y) <= max(1, self.Ny // 10):
                ax2.plot(
                    w.i * self.dx,
                    (w.start_k + w.end_k) / 2 * self.dz,
                    "wo",
                    markeredgecolor="k",
                    markersize=8,
                )
        plt.tight_layout()
        plt.savefig("co2_pcg_pressure_2d_slice.png", dpi=300)
        plt.close(fig2)
        print("-> Saved: co2_pcg_pressure_2d_slice.png")

    def generate_animation(self, filename="co2_plume_evolution_3d_slice.gif", fps=10):
        if not self.cfg.enable_animation or not self.S_history:
            return
        print(f"\n====== Generating Slice Animation ({len(self.S_history)} frames) ======")
        slice_y = self.get_slice_y()
        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(
            self.S_history[0],
            cmap="jet",
            vmin=0,
            vmax=1.0,
            extent=[0, self.Nx * self.dx, self.Nz * self.dz, 0],
        )
        fig.colorbar(im, ax=ax, label="CO2 Saturation")
        for w in self.cfg.wells:
            if abs(w.j - slice_y) <= max(1, self.Ny // 10):
                ax.plot(
                    w.i * self.dx,
                    (w.start_k + w.end_k) / 2 * self.dz,
                    "wo",
                    markeredgecolor="k",
                    markersize=8,
                )
        title = ax.set_title(f"CO2 Plume Slice (Y={slice_y}) - Day 0.0")
        ax.set_xlabel("Distance (m)")
        ax.set_ylabel("Depth (m)")

        def update(frame_idx):
            im.set_array(self.S_history[frame_idx])
            current_day = min(frame_idx * self.cfg.anim_dt, self.cfg.total_days)
            title.set_text(f"CO2 Plume Slice (Y={slice_y}) - Day {current_day:.1f}")
            return [im, title]

        ani = animation.FuncAnimation(fig, update, frames=len(self.S_history), blit=True)
        ani.save(filename, writer="pillow", fps=fps)
        print(f"-> Animation successfully saved to {filename}")
        plt.close()

    def init_simulation(self, P_top):
        self.well_rates.fill(0.0)
        self.wells_open[None] = 0
        self.boundary_co2_mass_kg[None] = 0.0
        self.frontier_epoch = 1
        if self.tight_halo:
            self.capacity_error[None] = 0
        if self.compact:
            self.block_map.fill(-1)
            self.support.fill(0)
            self.frontier.fill(0)
            self.source_blocks.fill(0)
            self.active_count[None] = 0
            self._packed.fill(0)
            self._active_ids.fill(-1)
            self.growth_events = []
        else:
            self.S.fill(0.0)
            self.S_new.fill(0.0)
            self.S_max.fill(0.0)
            self.theta.fill(1.0)
        self._kernel_init_pressure_and_sources(P_top)

    def saturation_numpy(self):
        return self.state_numpy(0)

    def history_numpy(self):
        return self.state_numpy(2)

    @ti.kernel
    def _kernel_mark_frontier_blocks(
        self,
        packed: ti.types.ndarray(dtype=ti.f64, ndim=2),
        active_ids: ti.types.ndarray(dtype=ti.i32, ndim=1),
    ):
        for I in ti.grouped(self.support):
            self.support[I] = self.source_blocks[I]
            self.frontier[I] = 0
        for index in range(self.active_count[None] * self.block_cells):
            if packed[0, index] != 0.0:
                block = active_ids[index // self.block_cells]
                bi = block // (self.block_shape[1] * self.block_shape[2])
                bj = block // self.block_shape[2] % self.block_shape[1]
                bk = block % self.block_shape[2]
                ti.atomic_or(self.support[bi, bj, bk], 1)


    @ti.kernel
    def _kernel_activate_frontier_blocks(
        self,
        active_ids: ti.types.ndarray(dtype=ti.i32, ndim=1),
    ):
        for bi, bj, bk in self.frontier:
            if self.frontier[bi, bj, bk] != 0 and self.block_map[bi, bj, bk] < 0:
                slot = ti.atomic_add(self.active_count[None], 1)
                assert slot < active_ids.shape[0], "Compact block capacity was exceeded"
                self.block_map[bi, bj, bk] = slot
                active_ids[slot] = (bi * self.block_shape[1] + bj) * self.block_shape[2] + bk


    def prepare_sparse_transport(self, substeps=1):
        if not self.compact:
            return
        if substeps < 1:
            raise ValueError("substeps must be positive")
        if self.tight_halo:
            if self.capacity < self.possible_blocks:
                self._kernel_build_capacity_bounds(self._packed, self._active_ids)
                self._kernel_mark_reachable_blocks(int(substeps))
                self._grow_capacity(int(self._kernel_required_capacity()))
        else:
            radius = (int(substeps) + self.block_size - 1) // self.block_size
            self._kernel_mark_frontier_blocks(self._packed, self._active_ids)
            self._kernel_expand_support(radius)
            self._grow_capacity(int(self._kernel_required_capacity()))
            self._kernel_activate_frontier_blocks(self._active_ids)

    def _count_allocated_blocks(self):
        return int(self.active_count[None]) if self.compact else self.possible_blocks

    def storage_stats(self):
        n = self.Nx * self.Ny * self.Nz
        allocated = self._count_allocated_blocks()
        active_bytes = 4 * 8 * allocated * self.block_cells if self.compact else 4 * 8 * n
        reserved_bytes = 4 * 8 * self.capacity * self.block_cells if self.compact else 4 * 8 * n
        dense_fields = (14 if self.cfg.reuse_pcg_buffer else 15) - (0 if self.dense_source else 1)
        list_bytes = 8 * max(1, len(self.well_geometry)) + 4
        metadata = (
            4 * (10 if self.tight_halo else 4) * self.possible_blocks
            + 4 * self.capacity
            + 4
            + (4 if self.tight_halo else 0)
            if self.compact
            else 0
        )
        return dict(
            allocated_blocks=allocated,
            possible_blocks=self.possible_blocks,
            allocated_block_fraction=allocated / self.possible_blocks,
            capacity_blocks=self.capacity if self.compact else None,
            capacity_block_fraction=self.capacity / self.possible_blocks if self.compact else None,
            transport_field_payload_MiB=active_bytes / 2**20,
            transport_reserved_array_MiB=reserved_bytes / 2**20,
            core_field_payload_MiB=(dense_fields * 8 * n + active_bytes + list_bytes) / 2**20,
            core_reserved_array_MiB=(dense_fields * 8 * n + reserved_bytes + list_bytes) / 2**20,
            source_storage=self.cfg.source_storage,
            source_array_payload_MiB=(8 * n + list_bytes if self.dense_source else list_bytes)
            / 2**20,
            halo_mode=self.cfg.halo_mode,
            pointer_table_slots=0,
            index_and_frontier_estimate_MiB=metadata / 2**20,
            pointer_and_frontier_estimate_MiB=metadata / 2**20,
            pcg_buffer_reused=bool(self.cfg.reuse_pcg_buffer),
            capacity_growth_events=list(self.growth_events),
        )

    @ti.kernel
    def _kernel_seed_values(
        self,
        packed: ti.types.ndarray(dtype=ti.f64, ndim=2),
        values: ti.types.ndarray(dtype=ti.f64, ndim=3),
        history: ti.types.ndarray(dtype=ti.f64, ndim=3),
    ):
        for i, j, k in ti.ndrange(self.Nx, self.Ny, self.Nz):
            if values[i, j, k] != 0.0 or history[i, j, k] != 0.0:
                self._write_state(packed, 0, i, j, k, values[i, j, k])
                self._write_state(packed, 2, i, j, k, history[i, j, k])


    def _stage(self, name, function, *args, **kwargs):
        if not self.cfg.profile:
            return function(*args, **kwargs)
        ti.sync()
        start = time.perf_counter()
        result = function(*args, **kwargs)
        ti.sync()
        self.phase_seconds[name] += time.perf_counter() - start
        return result

    def export_state(self, filename, day):
        np.savez_compressed(
            filename,
            pressure_bar=self.P.to_numpy(),
            saturation=self.saturation_numpy(),
            s_max=self.history_numpy(),
            time_days=float(day),
            array_order="x,y,z",
            config_json=json.dumps(asdict(self.cfg), sort_keys=True),
        )

    def _pressure_step(self):
        self.P_old.copy_from(self.P)
        self._kernelcompute_transmissibility(self._packed)

    def _transport_step(self, dt):
        self._kernel_compute_inflow_limiter(self._packed, self._active_ids, dt)
        self._kernelstep_saturation(self._packed, self._active_ids, dt)
        self._kernelupdate_S(self._packed)

    def warm_up(self):
        self.init_simulation(self.cfg.P_top_init)
        self.setup_wells(self.cfg.wells)
        self._pressure_step()
        self.solve_pressure_cg(max_iters=2, tol=self.cfg.pressure_tol)
        self._kernel_rescale_s_for_pressure(self._packed, self._active_ids)
        self._kernel_find_max_velocity(self._packed, self._active_ids)
        self.prepare_sparse_transport()
        self.prepare_transport_substep()
        self._transport_step(1e-05)
        self.check_transport_capacity()
        self.storage_stats()
        self._warm_pcg_kernels()
        self._kernelshut_in_wells()
        ti.sync()
        self.init_simulation(self.cfg.P_top_init)
        self.setup_wells(self.cfg.wells)
        ti.sync()

    @ti.kernel
    def _kernel_saturation_bounds(
        self, packed: ti.types.ndarray(dtype=ti.f64, ndim=2),
        active_ids: ti.types.ndarray(dtype=ti.i32, ndim=1),
    ) -> ti.types.vector(2, ti.f64):
        lo = 0.0
        hi = 0.0
        if ti.static(self.compact):
            for index in range(self.active_count[None]*self.block_cells):
                i,j,k = self._cell_from_index(active_ids,index)
                if i < self.Nx and j < self.Ny and k < self.Nz:
                    v = packed[0,index]
                    lo = ti.min(lo,v)
                    hi = ti.max(hi,v)
        else:
            for i,j,k in self.P:
                v = self.S[i,j,k]
                lo = ti.min(lo,v)
                hi = ti.max(hi,v)
        return ti.Vector([lo,hi])

    def get_saturation_bounds(self):
        result = self._kernel_saturation_bounds(self._packed,self._active_ids)
        return float(result[0]),float(result[1])

    def mass_budget(self, injected_kg, day):
        stored = float(self._kernelcalc_accumulated_mass(self._packed, self._active_ids))
        boundary = float(self.boundary_co2_mass_kg[None])
        residual = injected_kg - boundary - stored
        rel = abs(residual)/max(abs(injected_kg),1.0)
        smin,smax = self.get_saturation_bounds()
        # Avoid silently accepting physically invalid S or incomplete flux book-keeping.
        if not np.isfinite(residual) or not np.isfinite(smax) or not np.isfinite(smin):
            raise FloatingPointError(f"Non-finite mass/bounds on day {day}")
        allowance = max(self.cfg.mass_atol_kg,self.cfg.mass_rtol*abs(injected_kg))
        if abs(residual) > allowance:
            raise RuntimeError(
                f"Day {day:g}: CO2 mass balance failed: injected={injected_kg:.9g} kg, "
                f"stored={stored:.9g} kg, boundary_out={boundary:.9g} kg, "
                f"residual={residual:.9g} kg, allowance={allowance:.9g} kg."
            )
        if self.cfg.fail_on_bounds and (smin < -self.cfg.bounds_tol or smax > 1+self.cfg.bounds_tol):
            raise RuntimeError(
                f"Day {day:g}: nonphysical saturation min={smin:.8g}, max={smax:.8g}. "
                "No conservative algorithm can legitimately clip this away; "
                "reduce injection rate/pressure-dt or use a fully implicit bounded transport scheme. "
                "Use --allow-overfill only for diagnostic (not production) runs."
            )
        return dict(day=float(day), injected_co2_kg=float(injected_kg),
                    stored_co2_kg=stored, boundary_net_out_co2_kg=boundary,
                    mass_residual_kg=residual, mass_relative_error=rel,
                    saturation_min=smin,saturation_max=smax,
                    active_blocks=int(self._count_allocated_blocks()),
                    capacity_blocks=int(self.capacity))

    def run(self, memory_sampler=None):
        print(f"Storage={self.cfg.storage} block={self.block_size} FP64; "
              f"hydrostatic={self.cfg.hydrostatic}; PCG={self.cfg.pcg_mode}")
        self.warm_up()  # includes reset of warm-up transport and boundary ledger
        self.activity_records = [{"day": 0.0, **self.storage_stats()}]
        self.phase_seconds = {name:0.0 for name in self.phase_seconds}
        comparison = ComparisonNPZ3DWriter(self) if self.cfg.save_comparison_data else None
        mass_records=[]
        steps=int(round(self.cfg.total_days/self.cfg.pressure_dt))
        injected_kg=0.0
        well_mass_kg_day=sum(w.tons_per_year*1000.0/365.0 for w in self.cfg.wells)
        exit_counts={}
        iters_total=0
        transport_substeps=0
        shut_in=False
        excluded_output_s=0.0
        next_anim_day=self.cfg.anim_dt
        if self.cfg.enable_animation:
            self.S_history=[self.saturation_numpy()[:,self.get_slice_y(),:].T]
        if memory_sampler is not None:
            memory_sampler.start()
        ti.sync()
        tick=time.perf_counter()
        for step in range(steps):
            day=step*self.cfg.pressure_dt
            if day >= self.cfg.injection_days and not shut_in:
                self._kernelshut_in_wells()
                shut_in=True
            self._stage("pressure_setup",self._pressure_step)
            iterations=self._stage("pressure_solve",self.solve_pressure_cg,
                                   max_iters=self.cfg.pressure_max_iters,tol=self.cfg.pressure_tol)
            if self.last_pressure_reason == "max_iters":
                raise RuntimeError(f"Day {day:g}: PCG reached maximum iterations without converging")
            iters_total+=iterations
            reason=self.last_pressure_reason
            exit_counts[reason]=exit_counts.get(reason,0)+1
            self._kernel_rescale_s_for_pressure(self._packed, self._active_ids)
            # Recompute outflow CFL after each conservative transport update.
            remaining=self.cfg.pressure_dt
            substeps=0
            self.current_day=day
            while remaining > 1e-12*self.cfg.pressure_dt:
                if substeps >= 50000:
                    raise RuntimeError(f"Day {day:g}: >50000 substeps; decrease --pressure-dt")
                if self.compact:
                    self._stage("activation", self.prepare_sparse_transport, 1)
                    if self.tight_halo:
                        # Tight: reserve capacity AND activate the required blocks.
                        self._stage("activation", self.prepare_transport_substep)
                        self.check_transport_capacity()
                        if self.wells_open[None] != 0 and int(self.active_count[None]) == 0:
                            raise RuntimeError(f"Day {day:g}: injection blocks were not activated")
                self._stage("cfl", self._kernel_find_max_velocity, self._packed, self._active_ids)
                vmax=float(self.max_v[None])
                dt=min(remaining,0.5/(vmax+1e-30))
                if not np.isfinite(dt) or dt <= 1e-13*self.cfg.pressure_dt:
                    raise RuntimeError(f"Day {day:g}: invalid transport step dt={dt}")
                self._stage("transport", self._transport_step, dt)
                remaining-=dt
                substeps+=1
            transport_substeps+=substeps
            # Accumulate the prescribed injection mass in kg.
            if day < self.cfg.injection_days - 1e-12:
                injected_kg += well_mass_kg_day*self.cfg.pressure_dt
            completed=(step+1)*self.cfg.pressure_dt
            at_inj_end=abs(completed-self.cfg.injection_days)<1e-8
            log_now=(self.cfg.log_every>0 and (step+1)%self.cfg.log_every==0)
            annual=abs(completed/365.0-round(completed/365.0))<1e-8
            compare_now=comparison is not None and comparison.is_due(step+1)
            animate_now=self.cfg.enable_animation and completed+1e-8>=next_anim_day
            if annual or log_now or at_inj_end or compare_now or (step==steps-1) or animate_now:
                ti.sync()
                t0=time.perf_counter()
                if annual or log_now or at_inj_end or (step==steps-1):
                    row=self.mass_budget(injected_kg,completed)
                    mass_records.append(row)
                    self.activity_records.append({"day":completed,**self.storage_stats()})
                    if log_now or annual or step==steps-1:
                        print(f"[DAY {completed:g}] PCG={iterations} substeps={substeps} "
                              f"blocks={row['active_blocks']}/{self.possible_blocks} "
                              f"S=[{row['saturation_min']:.4g},{row['saturation_max']:.4g}] "
                              f"balance={row['mass_residual_kg']:.6g} kg",flush=True)
                if at_inj_end:
                    if self.cfg.save_states:
                        self.export_state("state_end_injection.npz",completed)
                    if self.cfg.plots:
                        self.save_saturation_snapshot("end_of_injection","End injection")
                if compare_now:
                    comparison.record(self,completed)
                if animate_now:
                    self.S_history.append(self.saturation_numpy()[:,self.get_slice_y(),:].T)
                    next_anim_day+=self.cfg.anim_dt
                ti.sync()
                excluded_output_s+=time.perf_counter()-t0
        ti.sync()
        loop_s=time.perf_counter()-tick
        solver_s=loop_s-excluded_output_s
        if memory_sampler is not None:
            memory_sampler.stop()
            memory_sampler.write_csv("memory_samples.csv")
        final_budget=self.mass_budget(injected_kg,self.cfg.total_days)
        if self.cfg.save_states:
            self.export_state("state_final.npz",self.cfg.total_days)
        with open("co2_mass_budget.csv","w",newline="") as handle:
            writer=csv.DictWriter(handle,fieldnames=list(mass_records[0].keys()))
            writer.writeheader()
            writer.writerows(mass_records)
        if comparison is not None:
            comparison.write()
        peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss_mib=peak_rss/(2**20 if sys.platform=="darwin" else 1024)
        self.summary=dict(
            config=asdict(self.cfg), solver_wall_s=solver_s,loop_wall_s=loop_s,
            excluded_output_s=excluded_output_s,pressure_steps=steps,
            transport_substeps=transport_substeps,total_pcg_iterations=iters_total,
            pcg_exit_counts=exit_counts,final_pressure_residual_sq=self.last_pressure_residual_sq,
            measured_phase_seconds=dict(self.phase_seconds),
            mass_budget=final_budget,mass_budget_csv="co2_mass_budget.csv",
            storage=self.storage_stats(),activity=self.activity_records,
            process_lifetime_peak_RSS_MiB=rss_mib,
            sampled_process_GPU_peak_MiB=memory_sampler.peak_mib if memory_sampler else None,
            sampled_solver_peak_RSS_MiB=memory_sampler.host_peak_mib if memory_sampler else None,
            GPU_memory_samples=memory_sampler.samples if memory_sampler else 0,
            comparison_npz=self.cfg.comparison_output_file if comparison is not None else None,
            note=("CO2 mass ledger: injection = stored + signed lateral boundary "
                  "outflow + numerical residual. The transport update preserves mass "
                  "without saturation clipping; the pressure update includes volume feedback."),
            taichi_version=ti.__version__,numpy_version=np.__version__)
        Path("summary.json").write_text(json.dumps(self.summary,indent=2),encoding="utf-8")
        print("="*65)
        print(f"Solver time: {solver_s:.6f} s; total PCG iterations: {iters_total}")
        print(f"Injected: {final_budget['injected_co2_kg']:.9g} kg; "
              f"Stored: {final_budget['stored_co2_kg']:.9g} kg; "
              f"Boundary out: {final_budget['boundary_net_out_co2_kg']:.9g} kg")
        print(f"Mass balance residual: {final_budget['mass_residual_kg']:.9g} kg "
              f"(relative {final_budget['mass_relative_error']:.3e})")
        print(f"Active blocks: {final_budget['active_blocks']}/{self.possible_blocks}; "
              f"capacity: {final_budget['capacity_blocks']}")
        if self.cfg.profile:
            print("\n====== PROFILED PHASES (includes synchronization) ======")
            for name, duration in self.phase_seconds.items():
                print(f"{name:20s}: {duration:.6f} s")
            print("Stage profiling uses synchronized phase timings.")
        return self.summary

    @ti.func
    def _step_cell(self, packed: ti.template(), i, j, k, current_dt, storage_index):
        if i < self.Nx and j < self.Ny and k < self.Nz:
            if i == 0 or i == self.Nx - 1 or j == 0 or j == self.Ny - 1:
                if ti.static(self.compact):
                    packed[1, storage_index] = packed[0, storage_index]
                else:
                    self.S_new[i, j, k] = self.S[i, j, k]
            else:
                vr,vl,vf,vb,vd,vu = self.co2_faces(packed,i,j,k)
                tc = self._read_theta(packed,i,j,k)
                tr = 1.0 if i == self.Nx-2 else self._read_theta(packed,i+1,j,k)
                tl = 1.0 if i == 1 else self._read_theta(packed,i-1,j,k)
                tf = 1.0 if j == self.Ny-2 else self._read_theta(packed,i,j+1,k)
                tb = 1.0 if j == 1 else self._read_theta(packed,i,j-1,k)
                vr = self._limited(vr, tc, tr)
                vl = self._limited(vl, tl, tc)
                vf = self._limited(vf, tc, tf)
                vb = self._limited(vb, tb, tc)
                if k < self.Nz - 1:
                    vd = self._limited(vd, tc, self._read_theta(packed,i,j,k+1))
                if k > 0:
                    vu = self._limited(vu, self._read_theta(packed,i,j,k-1), tc)
                # Boundary ledger uses the same limited face fluxes as the
                # FV cell update. Fixed-pressure x/y boundary cells are external
                # CO2-free reservoirs; signed outflow is positive from domain.
                # vel is reference-CO2-volume flux [m/day]. Convert to kg:
                # mass = rho_ref * vel * face_area * dt.
                leak_rate = 0.0
                if i == 1:
                    leak_rate -= vl * (self.dy * self.dz)
                if i == self.Nx - 2:
                    leak_rate += vr * (self.dy * self.dz)
                if j == 1:
                    leak_rate -= vb * (self.dx * self.dz)
                if j == self.Ny - 2:
                    leak_rate += vf * (self.dx * self.dz)
                if leak_rate != 0.0:
                    ti.atomic_add(self.boundary_co2_mass_kg[None],
                                  leak_rate * current_dt * self.rho_c)
                net = ((vl-vr)/self.dx + (vb-vf)/self.dy + (vu-vd)/self.dz)
                qref = self._source_rate(i, j, k) / (self.dx * self.dy * self.dz)
                # Taichi 1.7.1: define locals before ti.static branches;
                # a name first assigned inside a branch is not visible afterward.
                sc_old = ti.cast(0.0, ti.f64)
                if ti.static(self.compact):
                    sc_old = packed[0, storage_index]
                else:
                    sc_old = self.S[i, j, k]
                sc_new = sc_old + current_dt * (net + qref) / (
                    self.phi[i, j, k] * self.get_b_c(self.P[i, j, k])
                )
                # No clipping: preserve the conservative update.
                if ti.static(self.compact):
                    packed[1, storage_index] = sc_new
                else:
                    self.S_new[i, j, k] = sc_new

    def state_numpy(self, component):
        if not self.compact:
            return (self.S, self.S_new, self.S_max)[component].to_numpy().copy()
        result = np.zeros((self.Nx, self.Ny, self.Nz), dtype=np.float64)
        count = int(self.active_count[None])
        values = self._packed.to_numpy()[component].reshape(
            self.capacity, self.block_size, self.block_size, self.block_size
        )
        ids = self._active_ids.to_numpy()[:count]
        for slot, flat in enumerate(ids):
            bi = int(flat) // (self.block_shape[1] * self.block_shape[2])
            bj = int(flat) // self.block_shape[2] % self.block_shape[1]
            bk = int(flat) % self.block_shape[2]
            i, j, k = (bi * self.block_size, bj * self.block_size, bk * self.block_size)
            ni, nj, nk = (
                min(self.block_size, self.Nx - i),
                min(self.block_size, self.Ny - j),
                min(self.block_size, self.Nz - k),
            )
            result[i : i + ni, j : j + nj, k : k + nk] = values[slot, :ni, :nj, :nk]
        return result

    @ti.kernel
    def _kernel_expand_support(
        self,
        radius: int,
    ):
        for bi, bj, bk in self.support:
            if self.support[bi, bj, bk] != 0:
                for i in range(
                    ti.max(0, bi - radius), ti.min(self.block_shape[0], bi + radius + 1)
                ):
                    for j in range(
                        ti.max(0, bj - radius), ti.min(self.block_shape[1], bj + radius + 1)
                    ):
                        for k in range(
                            ti.max(0, bk - radius), ti.min(self.block_shape[2], bk + radius + 1)
                        ):
                            ti.atomic_or(self.frontier[i, j, k], 1)


    @ti.kernel
    def _kernel_required_capacity(
        self,
    ) -> ti.i32:
        extra = 0
        for I in ti.grouped(self.frontier):
            if self.frontier[I] != 0 and self.block_map[I] < 0:
                extra += 1
        return self.active_count[None] + extra


    def _grow_capacity(self, required):
        if required <= self.capacity:
            return
        if required > self.possible_blocks:
            raise RuntimeError("Requested more blocks than the physical grid contains")
        new_capacity = min(self.possible_blocks, max(required, 2 * self.capacity))
        new_states = ti.ndarray(dtype=ti.f64, shape=(4, new_capacity * self.block_cells))
        new_ids = ti.ndarray(dtype=ti.i32, shape=new_capacity)
        new_states.fill(0.0)
        new_ids.fill(-1)
        count = int(self.active_count[None])
        copy_compact_arrays(
            self._packed, self._active_ids, new_states, new_ids, count, self.block_cells
        )
        ti.sync()
        event = dict(
            day=float(self.current_day),
            old_capacity=self.capacity,
            new_capacity=new_capacity,
            required_blocks=int(required),
        )
        self.growth_events.append(event)
        print(
            f"Compact capacity grew: {self.capacity} -> {new_capacity} blocks; day {self.current_day:g}",
            flush=True,
        )
        self._packed, self._active_ids = (new_states, new_ids)
        self.capacity = new_capacity

    @ti.kernel
    def _kernel_mark_seed_blocks(
        self,
        values: ti.types.ndarray(dtype=ti.f64, ndim=3),
        history: ti.types.ndarray(dtype=ti.f64, ndim=3),
    ):
        for i, j, k in ti.ndrange(self.Nx, self.Ny, self.Nz):
            if values[i, j, k] != 0.0 or history[i, j, k] != 0.0:
                ti.atomic_or(
                    self.frontier[i // self.block_size, j // self.block_size, k // self.block_size],
                    1,
                )


    def seed_co2(self, values, history):
        shape = (self.Nx, self.Ny, self.Nz)
        values = np.ascontiguousarray(values, dtype=np.float64)
        history = np.ascontiguousarray(history, dtype=np.float64)
        if (
            values.shape != shape
            or history.shape != shape
            or (not np.all(np.isfinite(values)))
            or (not np.all(np.isfinite(history)))
        ):
            raise ValueError(
                "Initial saturation/history must be finite arrays with the physical grid shape"
            )
        if self.compact:
            self.frontier.fill(0)
            self._kernel_mark_seed_blocks(values, history)
            self._grow_capacity(int(self._kernel_required_capacity()))
            self._kernel_activate_frontier_blocks(self._active_ids)
        self._kernel_seed_values(self._packed, values, history)

    @ti.func
    def _state_index(self, i, j, k):
        slot = self.block_map[i // self.block_size, j // self.block_size, k // self.block_size]
        local = (
            i % self.block_size * self.block_size + j % self.block_size
        ) * self.block_size + k % self.block_size
        return (slot, slot * self.block_cells + local)

    @ti.func
    def _read_state(self, packed: ti.template(), component: ti.template(), i, j, k):
        value = 0.0
        if ti.static(self.compact):
            slot, index = self._state_index(i, j, k)
            if slot >= 0:
                value = packed[component, index]
        elif ti.static(component == 0):
            value = self.S[i, j, k]
        elif ti.static(component == 1):
            value = self.S_new[i, j, k]
        else:
            value = self.S_max[i, j, k]
        return value

    @ti.func
    def _write_state(self, packed: ti.template(), component: ti.template(), i, j, k, value):
        if ti.static(self.compact):
            slot, index = self._state_index(i, j, k)
            assert slot >= 0, "Transport wrote to an unallocated block"
            packed[component, index] = value
        elif ti.static(component == 0):
            self.S[i, j, k] = value
        elif ti.static(component == 1):
            self.S_new[i, j, k] = value
        else:
            self.S_max[i, j, k] = value

    @ti.func
    def _cell_from_index(self, active_ids: ti.template(), index):
        block = active_ids[index // self.block_cells]
        bi = block // (self.block_shape[1] * self.block_shape[2])
        bj = block // self.block_shape[2] % self.block_shape[1]
        bk = block % self.block_shape[2]
        local = index % self.block_cells
        i = bi * self.block_size + local // (self.block_size * self.block_size)
        j = bj * self.block_size + local // self.block_size % self.block_size
        k = bk * self.block_size + local % self.block_size
        return (i, j, k)

    @ti.func
    def _source_rate(self, i, j, k):
        value = 0.0
        if ti.static(self.dense_source):
            value = self.q[i, j, k]
        else:
            for w in ti.static(range(len(self.well_geometry))):
                wi, wj, ks, ke = ti.static(self.well_geometry[w])
                if i == wi and j == wj and (ks <= k <= ke):
                    if self.wells_open[None] != 0:
                        value += self.well_rates[w]
        return value

    @ti.kernel
    def _kernel_source_numpy(self, values: ti.types.ndarray(dtype=ti.f64, ndim=3)):
        for i, j, k in self.P:
            values[i, j, k] = self._source_rate(i, j, k)

    def source_numpy(self):
        values = np.empty((self.Nx, self.Ny, self.Nz), dtype=np.float64)
        self._kernel_source_numpy(values)
        return values

    @ti.kernel
    def _kernel_build_capacity_bounds(
        self,
        packed: ti.types.ndarray(dtype=ti.f64, ndim=2),
        active_ids: ti.types.ndarray(dtype=ti.i32, ndim=1),
    ):
        for I in ti.grouped(self.frontier):
            self.frontier[I] = 0
            self.support_bounds[I] = ti.Vector(
                [self.block_size, self.block_size, self.block_size, -1, -1, -1]
            )
        for slot in range(self.active_count[None]):
            lo_x, lo_y, lo_z = (self.block_size, self.block_size, self.block_size)
            hi_x, hi_y, hi_z = (-1, -1, -1)
            for offset in range(self.block_cells):
                if packed[0, slot * self.block_cells + offset] != 0.0:
                    x = offset // (self.block_size * self.block_size)
                    y = offset // self.block_size % self.block_size
                    z = offset % self.block_size
                    lo_x, lo_y, lo_z = (ti.min(lo_x, x), ti.min(lo_y, y), ti.min(lo_z, z))
                    hi_x, hi_y, hi_z = (ti.max(hi_x, x), ti.max(hi_y, y), ti.max(hi_z, z))
            block = active_ids[slot]
            bi = block // (self.block_shape[1] * self.block_shape[2])
            bj = block // self.block_shape[2] % self.block_shape[1]
            bk = block % self.block_shape[2]
            self.support_bounds[bi, bj, bk] = ti.Vector([lo_x, lo_y, lo_z, hi_x, hi_y, hi_z])
        for w in ti.static(range(len(self.well_geometry))):
            if self.wells_open[None] != 0 and self.well_rates[w] != 0.0:
                i, j, ks, ke = ti.static(self.well_geometry[w])
                for k in range(ks, ke + 1):
                    bi, bj, bk = (i // self.block_size, j // self.block_size, k // self.block_size)
                    x, y, z = (i % self.block_size, j % self.block_size, k % self.block_size)
                    ti.atomic_min(self.support_bounds[bi, bj, bk][0], x)
                    ti.atomic_min(self.support_bounds[bi, bj, bk][1], y)
                    ti.atomic_min(self.support_bounds[bi, bj, bk][2], z)
                    ti.atomic_max(self.support_bounds[bi, bj, bk][3], x)
                    ti.atomic_max(self.support_bounds[bi, bj, bk][4], y)
                    ti.atomic_max(self.support_bounds[bi, bj, bk][5], z)

    @ti.kernel
    def _kernel_mark_reachable_blocks(self, steps: int):
        for bi, bj, bk in self.frontier:
            bounds = self.support_bounds[bi, bj, bk]
            if bounds[3] >= 0:
                x0, x1 = (bi * self.block_size + bounds[0], bi * self.block_size + bounds[3])
                y0, y1 = (bj * self.block_size + bounds[1], bj * self.block_size + bounds[4])
                z0, z1 = (bk * self.block_size + bounds[2], bk * self.block_size + bounds[5])
                for i in range(
                    ti.max(0, (x0 - steps) // self.block_size),
                    ti.min(self.block_shape[0], (x1 + steps) // self.block_size + 1),
                ):
                    for j in range(
                        ti.max(0, (y0 - steps) // self.block_size),
                        ti.min(self.block_shape[1], (y1 + steps) // self.block_size + 1),
                    ):
                        for k in range(
                            ti.max(0, (z0 - steps) // self.block_size),
                            ti.min(self.block_shape[2], (z1 + steps) // self.block_size + 1),
                        ):
                            if self.block_map[i, j, k] < 0:
                                dx = ti.max(
                                    0,
                                    ti.max(
                                        x0 - ti.min((i + 1) * self.block_size - 1, self.Nx - 1),
                                        i * self.block_size - x1,
                                    ),
                                )
                                dy = ti.max(
                                    0,
                                    ti.max(
                                        y0 - ti.min((j + 1) * self.block_size - 1, self.Ny - 1),
                                        j * self.block_size - y1,
                                    ),
                                )
                                dz = ti.max(
                                    0,
                                    ti.max(
                                        z0 - ti.min((k + 1) * self.block_size - 1, self.Nz - 1),
                                        k * self.block_size - z1,
                                    ),
                                )
                                if dx + dy + dz <= steps:
                                    ti.atomic_or(self.frontier[i, j, k], 1)

    @ti.kernel
    def _kernel_mark_step_frontier(
        self,
        packed: ti.types.ndarray(dtype=ti.f64, ndim=2),
        active_ids: ti.types.ndarray(dtype=ti.i32, ndim=1),
        epoch: int,
    ):
        for w in ti.static(range(len(self.well_geometry))):
            if self.wells_open[None] != 0 and self.well_rates[w] != 0.0:
                i, j, ks, ke = ti.static(self.well_geometry[w])
                for k in range(ks, ke + 1):
                    ti.atomic_max(
                        self.frontier[
                            i // self.block_size, j // self.block_size, k // self.block_size
                        ],
                        epoch,
                    )
        for index in range(self.active_count[None] * self.block_cells):
            if packed[0, index] != 0.0:
                i, j, k = self._cell_from_index(active_ids, index)
                bi, bj, bk = (i // self.block_size, j // self.block_size, k // self.block_size)
                if i > 0 and i % self.block_size == 0:
                    ti.atomic_max(self.frontier[bi - 1, bj, bk], epoch)
                if i + 1 < self.Nx and (i + 1) % self.block_size == 0:
                    ti.atomic_max(self.frontier[bi + 1, bj, bk], epoch)
                if j > 0 and j % self.block_size == 0:
                    ti.atomic_max(self.frontier[bi, bj - 1, bk], epoch)
                if j + 1 < self.Ny and (j + 1) % self.block_size == 0:
                    ti.atomic_max(self.frontier[bi, bj + 1, bk], epoch)
                if k > 0 and k % self.block_size == 0:
                    ti.atomic_max(self.frontier[bi, bj, bk - 1], epoch)
                if k + 1 < self.Nz and (k + 1) % self.block_size == 0:
                    ti.atomic_max(self.frontier[bi, bj, bk + 1], epoch)

    @ti.kernel
    def _kernel_activate_step_blocks(
        self, active_ids: ti.types.ndarray(dtype=ti.i32, ndim=1), epoch: int
    ):
        for bi, bj, bk in self.frontier:
            if self.frontier[bi, bj, bk] == epoch and self.block_map[bi, bj, bk] < 0:
                slot = ti.atomic_add(self.active_count[None], 1)
                if slot < active_ids.shape[0]:
                    self.block_map[bi, bj, bk] = slot
                    active_ids[slot] = (bi * self.block_shape[1] + bj) * self.block_shape[2] + bk
                else:
                    ti.atomic_add(self.active_count[None], -1)
                    ti.atomic_or(self.capacity_error[None], 1)

    def prepare_transport_substep(self):
        if not self.tight_halo:
            return
        self.frontier_epoch += 1
        if self.frontier_epoch >= 2**31 - 1:
            self.frontier.fill(0)
            self.frontier_epoch = 2
        self._kernel_mark_step_frontier(self._packed, self._active_ids, self.frontier_epoch)
        self._kernel_activate_step_blocks(self._active_ids, self.frontier_epoch)

    def check_transport_capacity(self):
        if self.tight_halo and int(self.capacity_error[None]) != 0:
            raise RuntimeError(
                "Transport exceeded the reserved reachable-block capacity. Run stopped before accepting results."
            )

    @ti.kernel
    def _kernel_cg_init_norms(
        self,
        packed: ti.types.ndarray(dtype=ti.f64, ndim=2),
    ) -> ti.types.vector(2, ti.f64):
        rr = 0.0
        rz = 0.0
        for i, j, k in self.P:
            if i == 0 or i == self.Nx - 1 or j == 0 or (j == self.Ny - 1):
                self.r[i, j, k] = 0.0
                self.z[i, j, k] = 0.0
                self.p[i, j, k] = 0.0
            else:
                T_R = self.T_x[i, j, k]
                T_L = self.T_x[i - 1, j, k]
                T_F = self.T_y[i, j, k]
                T_Bck = self.T_y[i, j - 1, k]
                T_Btm = self.T_z[i, j, k]
                T_T = self.T_z[i, j, k - 1] if k > 0 else 0.0
                C_t = self.c_w * (
                    1.0 - self._read_state(packed, 0, i, j, k)
                ) + self.c_c * self._read_state(packed, 0, i, j, k)
                V_acc = self.phi[i, j, k] * C_t / self.cfg.pressure_dt
                sum_T = T_L + T_R + T_F + T_Bck + T_Btm + T_T + V_acc
                if sum_T > 1e-06:
                    G_Btm = self.G_z[i, j, k]
                    G_T = self.G_z[i, j, k - 1] if k > 0 else 0.0
                    q_src = self._source_rate(i, j, k) / (self.dx * self.dy * self.dz)
                    q_actual = q_src / self.get_b_c(self.P_old[i, j, k])
                    b_val = q_actual + G_T - G_Btm + V_acc * self.P_old[i, j, k]
                    # Conservative inventory is never clipped. A positive
                    # volume discrepancy raises pressure at the following step.
                    b_val += (self.phi[i, j, k]
                              * ti.max(self._read_state(packed, 0, i, j, k) - 1.0, 0.0)
                              / self.cfg.pressure_dt)
                    Ax = sum_T * self.P[i, j, k] - (
                        T_L * self.P[i - 1, j, k]
                        + T_R * self.P[i + 1, j, k]
                        + T_Bck * self.P[i, j - 1, k]
                        + T_F * self.P[i, j + 1, k]
                        + T_Btm * (self.P[i, j, k + 1] if k + 1 < self.Nz else 0.0)
                        + T_T * (self.P[i, j, k - 1] if k > 0 else 0.0)
                    )
                    self.r[i, j, k] = b_val - Ax
                    self.z[i, j, k] = self.r[i, j, k] / sum_T
                    self.p[i, j, k] = self.z[i, j, k]
                else:
                    self.r[i, j, k] = 0.0
                    self.z[i, j, k] = 0.0
                    self.p[i, j, k] = 0.0
            rr += self.r[i, j, k] * self.r[i, j, k]
            rz += self.r[i, j, k] * self.z[i, j, k]
        return ti.Vector([rr, rz])

    @ti.kernel
    def _kernel_Ap_dot(
        self,
        packed: ti.types.ndarray(dtype=ti.f64, ndim=2),
    ) -> FLOAT_TYPE:
        pAp = 0.0
        for i, j, k in self.P:
            if i == 0 or i == self.Nx - 1 or j == 0 or (j == self.Ny - 1):
                self.Ap[i, j, k] = 0.0
            else:
                T_R = self.T_x[i, j, k]
                T_L = self.T_x[i - 1, j, k]
                T_F = self.T_y[i, j, k]
                T_Bck = self.T_y[i, j - 1, k]
                T_Btm = self.T_z[i, j, k]
                T_T = self.T_z[i, j, k - 1] if k > 0 else 0.0
                C_t = self.c_w * (
                    1.0 - self._read_state(packed, 0, i, j, k)
                ) + self.c_c * self._read_state(packed, 0, i, j, k)
                sum_T = (
                    T_L
                    + T_R
                    + T_F
                    + T_Bck
                    + T_Btm
                    + T_T
                    + self.phi[i, j, k] * C_t / self.cfg.pressure_dt
                )
                if sum_T > 1e-06:
                    self.Ap[i, j, k] = sum_T * self.p[i, j, k] - (
                        T_L * self.p[i - 1, j, k]
                        + T_R * self.p[i + 1, j, k]
                        + T_Bck * self.p[i, j - 1, k]
                        + T_F * self.p[i, j + 1, k]
                        + T_Btm * (self.p[i, j, k + 1] if k + 1 < self.Nz else 0.0)
                        + T_T * (self.p[i, j, k - 1] if k > 0 else 0.0)
                    )
                else:
                    self.Ap[i, j, k] = 0.0
            pAp += self.p[i, j, k] * self.Ap[i, j, k]
        return pAp

    @ti.kernel
    def _kernel_update_P_r_norm(
        self,
        alpha: FLOAT_TYPE,
    ) -> FLOAT_TYPE:
        rr = 0.0
        for I in ti.grouped(self.P):
            self.P[I] += alpha * self.p[I]
            self.r[I] -= alpha * self.Ap[I]
            rr += self.r[I] * self.r[I]
        return rr

    @ti.kernel
    def _kernel_precondition_rz(
        self,
        packed: ti.types.ndarray(dtype=ti.f64, ndim=2),
    ) -> FLOAT_TYPE:
        rz = 0.0
        for i, j, k in self.r:
            if i == 0 or i == self.Nx - 1 or j == 0 or (j == self.Ny - 1):
                self.z[i, j, k] = 0.0
            else:
                T_R = self.T_x[i, j, k]
                T_L = self.T_x[i - 1, j, k]
                T_F = self.T_y[i, j, k]
                T_Bck = self.T_y[i, j - 1, k]
                T_Btm = self.T_z[i, j, k]
                T_T = self.T_z[i, j, k - 1] if k > 0 else 0.0
                C_t = self.c_w * (
                    1.0 - self._read_state(packed, 0, i, j, k)
                ) + self.c_c * self._read_state(packed, 0, i, j, k)
                sum_T = (
                    T_L
                    + T_R
                    + T_F
                    + T_Bck
                    + T_Btm
                    + T_T
                    + self.phi[i, j, k] * C_t / self.cfg.pressure_dt
                )
                if sum_T > 1e-06:
                    self.z[i, j, k] = self.r[i, j, k] / sum_T
                else:
                    self.z[i, j, k] = 0.0
            rz += self.r[i, j, k] * self.z[i, j, k]
        return rz

    def solve_pressure_cg(self, max_iters=200, tol=1e-05):
        if self.cfg.pcg_mode == "separate":
            return self.solve_pressure_cg_separate(max_iters=max_iters, tol=tol)
        if self.cfg.pcg_mode != "fused":
            raise ValueError("pcg_mode must be separate or fused")
        initial = self._kernel_cg_init_norms(self._packed)
        res_sq = float(initial[0])
        self.last_pressure_residual_sq = res_sq
        if res_sq < 1e-12:
            self.last_pressure_reason = "converged_initial"
            return 0
        rz_old = float(initial[1])
        for step in range(max_iters):
            pAp = float(self._kernel_Ap_dot(self._packed))
            if not np.isfinite(pAp) or not np.isfinite(rz_old):
                raise FloatingPointError("Non-finite PCG scalar")
            if pAp <= 0.0:
                raise FloatingPointError(f"Non-positive PCG curvature pAp={pAp:.3e}; residual_sq={res_sq:.3e}")
            alpha = rz_old / pAp
            res_sq = float(self._kernel_update_P_r_norm(alpha))
            self.last_pressure_residual_sq = res_sq
            if not np.isfinite(res_sq):
                raise FloatingPointError("Non-finite pressure residual")
            if res_sq < tol:
                self.last_pressure_reason = "converged"
                return step + 1
            rz_new = float(self._kernel_precondition_rz(self._packed))
            self._kernelcg_update_p(rz_new / rz_old)
            rz_old = rz_new
        self.last_pressure_reason = "max_iters"
        return max_iters

    def _warm_pcg_kernels(self):
        if self.cfg.pcg_mode == "fused":
            self._kernel_cg_init_norms(self._packed)
            self._kernel_Ap_dot(self._packed)
            self._kernel_update_P_r_norm(0.0)
            self._kernel_precondition_rz(self._packed)
        else:
            self._kernelcg_init(self._packed)
            self._kernelcompute_dot(self.r, self.r)
            self._kernelcompute_dot(self.r, self.z)
            self._kernelcompute_Ap(self._packed)
            self._kernelcompute_dot(self.p, self.Ap)
            self._kernelcg_update_P_r(0.0)
            self._kernelapply_jacobi_preconditioner(self._packed)
            self._kernelcompute_dot(self.r, self.z)
        self._kernelcg_update_p(0.0)





class ComparisonNPZ3DWriter:
    """Write comparison snapshots at the requested report times.

    Output pressure and saturation use (time,z,y,x); initial pressure uses
    (z,y,x). The simulation fields use (x,y,z).
    """
    def __init__(self, sim):
        cfg = sim.cfg
        dt = float(cfg.pressure_dt)
        total = float(cfg.total_days)
        inj = float(cfg.injection_days)
        spacing = float(cfg.comparison_interval_days)
        if not np.isfinite(spacing) or spacing <= 0.0:
            raise ValueError("comparison_interval_days must be positive")
        targets = [float(k * spacing) for k in range(1, int(np.floor(total / spacing + 1e-10)) + 1)]
        targets.extend([inj, total])
        targets = sorted({round(t, 10) for t in targets if 0.0 < t <= total + 1e-8})
        self.times_days = np.asarray(targets, dtype=np.float64)
        self.target_step = []
        for t in targets:
            exact_step = t / dt
            rounded_step = int(round(exact_step))
            if not np.isclose(exact_step, rounded_step, rtol=0, atol=1e-8):
                raise ValueError(f"Comparison day {t} does not fall on pressure_dt={dt} step; "
                                 "change --comparison-interval-days or --pressure-dt")
            self.target_step.append(rounded_step)
        self.next_index = 0
        self.output_file = cfg.comparison_output_file
        self.nx, self.ny, self.nz = sim.Nx, sim.Ny, sim.Nz
        self.dx, self.dy, self.dz = sim.dx, sim.dy, sim.dz
        self.injection_days, self.total_days = inj, total
        self.slice_y_index = sim.get_slice_y()
        self.temp = tempfile.TemporaryDirectory(prefix=".comparison_work_", dir=str(Path.cwd()))
        shape = (len(self.times_days), self.nz, self.ny, self.nx)
        self.pressure = np.lib.format.open_memmap(
            Path(self.temp.name) / "pressure.npy", mode="w+", dtype=np.float64, shape=shape)
        self.saturation = np.lib.format.open_memmap(
            Path(self.temp.name) / "saturation.npy", mode="w+", dtype=np.float64, shape=shape)
        self.p0_bar = np.transpose(sim.P.to_numpy(), (2,1,0)).copy()
        print(f"Jutul comparison snapshots: {self.times_days.tolist()} days; order=(time,z,y,x)")

    def is_due(self, pressure_step_number):
        return (self.next_index < len(self.target_step)
                and pressure_step_number == self.target_step[self.next_index])

    def record(self, sim, completed_day):
        if not self.is_due(int(round(completed_day / sim.cfg.pressure_dt))):
            raise RuntimeError(f"Unexpected comparison snapshot day {completed_day}")
        index = self.next_index
        self.pressure[index, :, :, :] = np.transpose(sim.P.to_numpy(), (2,1,0))
        self.saturation[index, :, :, :] = np.transpose(sim.saturation_numpy(), (2,1,0))
        self.next_index += 1

    def write(self):
        if self.next_index != len(self.times_days):
            raise RuntimeError(f"Missing comparison snapshots: {self.times_days[self.next_index:].tolist()}")
        self.pressure.flush()
        self.saturation.flush()
        try:
            np.savez_compressed(
                self.output_file,
                times_days=self.times_days,
                pressure_bar=self.pressure,
                saturation=self.saturation,
                p0_bar=self.p0_bar,
                nx=np.asarray([self.nx], dtype=np.int64),
                ny=np.asarray([self.ny], dtype=np.int64),
                nz=np.asarray([self.nz], dtype=np.int64),
                dx=np.asarray([self.dx], dtype=np.float64),
                dy=np.asarray([self.dy], dtype=np.float64),
                dz=np.asarray([self.dz], dtype=np.float64),
                injection_days=np.asarray([self.injection_days], dtype=np.float64),
                total_days=np.asarray([self.total_days], dtype=np.float64),
                slice_y_index=np.asarray([self.slice_y_index], dtype=np.int64),
            )
            print(f"Saved {self.output_file}: {len(self.times_days)} snapshots, "
                  f"shape={self.pressure.shape}")
        finally:
            self.pressure = None
            self.saturation = None
            self.temp.cleanup()


class ProcessGPUMemorySampler:
    """Sample process GPU memory and Linux RSS without changing solver kernels."""
    def __init__(self, interval=0.2):
        self.interval = interval
        self.peak_mib = None
        self.host_peak_mib = None
        self.samples = 0
        self.rows = []
        self.error = None
        self._stop = threading.Event()
        self._thread = None

    def _sample(self):
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5, check=True)
            gpu_mib = None
            for line in result.stdout.splitlines():
                fields = [x.strip() for x in line.split(",")]
                if len(fields) == 2 and fields[0] == str(os.getpid()):
                    gpu_mib = (gpu_mib or 0.0) + float(fields[1])
            host_mib = None
            try:
                with open('/proc/self/status', encoding='utf-8') as status:
                    for line in status:
                        if line.startswith('VmRSS:'):
                            host_mib = float(line.split()[1]) / 1024.0
                            break
            except OSError:
                pass
            if gpu_mib is not None:
                self.samples += 1
                self.peak_mib = max(self.peak_mib or 0.0, gpu_mib)
            if host_mib is not None:
                self.host_peak_mib = max(self.host_peak_mib or 0.0, host_mib)
            self.rows.append((time.perf_counter(), host_mib, gpu_mib))
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            self.error = str(exc)
            self._stop.set()

    def _worker(self):
        while not self._stop.wait(self.interval):
            self._sample()

    def start(self):
        self._sample()
        if not self._stop.is_set():
            self._thread = threading.Thread(target=self._worker, daemon=True)
            self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=6)
        if self.error is None:
            self._sample()

    def write_csv(self, path):
        with open(path, 'w', newline='', encoding='utf-8') as handle:
            writer = csv.writer(handle)
            writer.writerow(('monotonic_seconds', 'host_rss_mib', 'gpu_mib'))
            writer.writerows(self.rows)



def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    script_dir=Path(__file__).resolve().parent
    parser.add_argument("--input", default=str(script_dir/"reservoir_data_3d.npz"))
    parser.add_argument("--out", "--output-dir", dest="output", default=str(script_dir/"kimberlina_compact_output"))
    parser.add_argument("--arch",choices=("cuda","cpu"),default="cuda")
    parser.add_argument("--threads",type=int,default=int(os.environ.get("SLURM_CPUS_PER_TASK","8")))
    parser.add_argument("--days",type=float,default=7300.0)
    parser.add_argument("--injection-days",type=float,default=3650.0)
    parser.add_argument("--injection-rate",type=float,default=500000.0,help="CO2 tonnes/year, not kilograms")
    parser.add_argument("--well-i",type=int,default=None,help="Zero-based X grid cell; default Nx//2")
    parser.add_argument("--well-j",type=int,default=None,help="Zero-based Y grid cell; default Ny//2")
    parser.add_argument("--well-k-start",type=int,default=None,help="Zero-based first perforation; default int(0.70*Nz)")
    parser.add_argument("--well-k-end",type=int,default=None,help="Zero-based last perforation; default int(0.72*Nz)")
    parser.add_argument("--pressure-dt",type=float,default=1.0,help="days per IMPES pressure step")
    parser.add_argument("--tol",type=float,default=1e-7,help="PCG iterative squared residual threshold; initial check fixed 1e-12")
    parser.add_argument("--max-iters",type=int,default=2000)
    parser.add_argument("--pcg-mode",choices=("fused","separate"),default="fused")
    parser.add_argument("--source-storage",choices=("list","dense"),default="list")
    parser.add_argument("--halo-mode",choices=("coarse","tight"),default="coarse")
    parser.add_argument("--hydrostatic",choices=("compressible",),default="compressible",
                        help="Compressible hydrostatic pressure at cell-centered depths")
    parser.add_argument("--storage",choices=("compact","dense"),default="compact",help="Compare identical physics with packed or dense saturation storage")
    parser.add_argument("--block-size",type=int,default=8)
    parser.add_argument("--compact-capacity",type=int,default=128)
    parser.add_argument("--mass-rtol",type=float,default=1e-10)
    parser.add_argument("--mass-atol-kg",type=float,default=1e-3)
    parser.add_argument("--bounds-tol",type=float,default=1e-6)
    parser.add_argument("--allow-overfill",action="store_true",help="diagnostics only: permit S outside [0,1] (mass still tracked)")
    parser.add_argument("--log-every",type=int,default=100)
    parser.add_argument("--no-comparison",action="store_true")
    parser.add_argument("--comparison-interval-days",type=float,default=365.0)
    parser.add_argument("--no-save-states",action="store_true")
    parser.add_argument("--no-plots",action="store_true")
    parser.add_argument("--animation",action="store_true")
    parser.add_argument("--sample-memory",action="store_true")
    parser.add_argument("--profile",action="store_true")
    parser.add_argument("--debug",action="store_true")
    args=parser.parse_args()
    if args.pressure_dt <= 0 or args.days<=0 or not 0<=args.injection_days<=args.days:
        parser.error("require positive pressure-dt/days, 0<=injection-days<=days")
    if not np.isfinite(args.injection_rate) or args.injection_rate<0 or args.threads<1 or args.block_size<1 or args.compact_capacity<1:
        parser.error("injection-rate must be >=0; threads/block-size/compact-capacity must be >=1")
    if args.tol<=0 or args.max_iters<1 or args.mass_rtol<=0 or args.mass_atol_kg<0 or args.bounds_tol<0:
        parser.error("invalid tolerance or max iteration setting")
    for d,name in [(args.days,"days"),(args.injection_days,"injection-days")]:
        if abs(d/args.pressure_dt-round(d/args.pressure_dt))>1e-8:
            parser.error(f"--{name} must be an integer multiple of --pressure-dt")
    input_file=Path(args.input).expanduser().resolve()
    if not input_file.is_file():
        parser.error(f"Kimberlina input NPZ not found: {input_file}")
    out=Path(args.output).expanduser().resolve()
    out.mkdir(parents=True,exist_ok=True)
    with np.load(input_file,allow_pickle=False) as d:
        fields={k:np.asarray(d[k]).copy() for k in d.files}
    keys=("nx","ny","nz","dx","dy","dz","poro","kx","ky","kz")
    missing=[k for k in keys if k not in fields]
    if missing:
        parser.error(f"Missing input arrays: {missing}; expected original Kimberlina format")
    nx,ny,nz=(int(np.asarray(fields[k]).reshape(-1)[0]) for k in ("nx","ny","nz"))
    dx,dy,dz=(float(np.asarray(fields[k]).reshape(-1)[0]) for k in ("dx","dy","dz"))
    if min(nx,ny)<3 or nz<2 or min(dx,dy,dz)<=0:
        parser.error("require nx,ny >=3, nz>=2 and positive cell widths")
    geo={}
    for key in ("poro","kx","ky","kz"):
        geo[key]=np.ascontiguousarray(fields[key],dtype=np.float64)
        if geo[key].shape!=(nx,ny,nz) or not np.isfinite(geo[key]).all():
            parser.error(f"Input {key} has invalid shape/NaN; expected {(nx,ny,nz)}")
    if np.any(geo["poro"]<=0) or np.any(geo["poro"]>1):
        parser.error("poro must be in (0,1]")
    if any(np.any(geo[k]<0) for k in ("kx","ky","kz")):
        parser.error("permeabilities must be non-negative")
    wi=nx//2 if args.well_i is None else args.well_i
    wj=ny//2 if args.well_j is None else args.well_j
    ks=int(nz*.70) if args.well_k_start is None else args.well_k_start
    ke=int(nz*.72) if args.well_k_end is None else args.well_k_end
    if not (1<=wi<nx-1 and 1<=wj<ny-1 and 0<=ks<=ke<nz):
        parser.error("well must be inside x/y pressure boundaries; 0 <= kstart <= kend < nz")
    bottom=(nz-.5)*dz
    arg=np.exp(-4.4e-5*(100-100))-4.4e-5*1000*(9.80665e-5)*bottom
    if arg<=0:
        parser.error("compressible hydrostatic initial pressure is undefined at domain bottom")
    ti.init(arch=ti.cuda if args.arch=="cuda" else ti.cpu,enable_fallback=False,
            default_fp=FLOAT_TYPE,cpu_max_num_threads=args.threads,
            offline_cache=True,debug=args.debug)
    well=WellConfig(wi,wj,ks,ke,args.injection_rate)
    cfg=SimConfig(nx,ny,nz,dx,dy,dz,pressure_dt=args.pressure_dt,
        total_days=args.days,injection_days=args.injection_days,
        wells=[well],storage=args.storage,block_size=args.block_size,
        compact_capacity=args.compact_capacity,source_storage=args.source_storage,halo_mode=args.halo_mode,
        reuse_pcg_buffer=True,pcg_mode=args.pcg_mode,
        pressure_tol=args.tol,pressure_max_iters=args.max_iters,
        hydrostatic=args.hydrostatic,mass_rtol=args.mass_rtol,
        mass_atol_kg=args.mass_atol_kg,bounds_tol=args.bounds_tol,
        fail_on_bounds=not args.allow_overfill,
        save_comparison_data=not args.no_comparison,
        comparison_interval_days=args.comparison_interval_days,
        save_states=not args.no_save_states,plots=not args.no_plots,
        enable_animation=args.animation,anim_dt=10.0,profile=args.profile,
        log_every=args.log_every,plot_y_slices=[wj])
    sim=CO2Simulator3D(cfg,geo)
    os.chdir(out)
    print(f"[KIMBERLINA] Input: {input_file}")
    print(f"[KIMBERLINA] Output: {out}")
    print(f"[KIMBERLINA] Grid: {nx} x {ny} x {nz}; dx/dy/dz={dx}/{dy}/{dz} m")
    print(f"[KIMBERLINA] Injector (zero-based): ({wi},{wj},{ks}:{ke})")
    if cfg.plots:
        sim.plot_geology()
        sim.plot_3d_orthogonal_slices()
    sampler=ProcessGPUMemorySampler() if args.sample_memory and args.arch=="cuda" else None
    sim.run(memory_sampler=sampler)
    if cfg.plots:
        sim.visualize()
    if cfg.enable_animation:
        sim.generate_animation()

if __name__=="__main__":
    main()
