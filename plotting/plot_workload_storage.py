#!/usr/bin/env python3
"""Combine MF-IMPES profiling and dynamic storage into one 2x2 figure.
Run from CAGEO project root: python cageo_followup/plot_workload_storage.py
Inputs are existing CSVs; no simulation is performed.
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np

GRIDS = ['0.5M', '1M', '2M', '4M', '8M']
PHASES = ['pressure_setup', 'pressure_solve', 'cfl', 'activation', 'transport', 'other']
PHASE_LABELS = ['Pressure setup', 'PCG solve', 'CFL evaluation', 'Block activation', 'Transport update', 'Other operations']
PHASE_COLORS = ['#426e9c', '#79a9c8', '#d5a34a', '#7a9a83', '#9a78a0', '#b4b4b4']
GRID_COLORS = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#6B563C']
MARKERS = ['o', 's', '^', 'D', 'v']
STYLES = ['-', '--', '-.', '-', '--']


def read_csv(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis-dir', type=Path, default=Path('analysis/workload'))
    parser.add_argument('--runtime', type=Path, help='Override runtime CSV')
    parser.add_argument('--blocks', type=Path, help='Override block activity CSV')
    parser.add_argument('--out', type=Path, help='Output basename or PDF path')
    a = parser.parse_args()
    runtime = read_csv(a.runtime or a.analysis_dir / 'runtime_breakdown.csv')
    activity = read_csv(a.blocks or a.analysis_dir / 'block_activity.csv')
    out = a.out or a.analysis_dir / 'fig_workload_storage.pdf'
    out.parent.mkdir(parents=True, exist_ok=True)
    if len(runtime) != len(GRIDS) or set(r['grid'] for r in runtime) != set(GRIDS):
        raise ValueError('Runtime CSV must contain exactly one row per Kimberlina grid.')
    by_grid = {r['grid']: r for r in runtime}
    phases = np.array([[float(by_grid[g][k]) for k in PHASES] for g in GRIDS])
    totals = np.array([float(by_grid[g]['profiled_solver_wall_s']) for g in GRIDS])
    if not np.isfinite(phases).all() or not np.isfinite(totals).all() or np.any(phases < 0) or np.any(totals <= 0):
        raise ValueError('Invalid timing data.')
    if not np.allclose(phases.sum(axis=1), totals, rtol=1e-5, atol=1e-4):
        raise ValueError('Stage times do not sum to profiled solver time.')
    records = {}
    if set(r['grid'] for r in activity) != set(GRIDS):
        raise ValueError('Unexpected or missing grid in block CSV.')
    for g in GRIDS:
        rows = sorted((r for r in activity if r['grid'] == g), key=lambda r: float(r['years']))
        t = np.array([float(r['years']) for r in rows])
        fraction = np.array([100*float(r['allocated_block_fraction']) for r in rows])
        reserved = np.array([float(r['reserved_MiB']) for r in rows])
        if len(t) != 21 or not np.isfinite(np.r_[t, fraction, reserved]).all() or not np.allclose(t, np.arange(21)):
            raise ValueError(f'{g}: expected finite annual records from 0 to 20 years.')
        if np.any(np.diff(fraction)<-1e-10) or np.any(np.diff(reserved)<-1e-10) or np.any((fraction<0)|(fraction>100)) or np.any(reserved<0):
            raise ValueError(f'{g}: invalid cumulative storage records.')
        records[g] = t, fraction, reserved

    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.size': 10, 'axes.titlesize': 10.5,
        'axes.labelsize': 10, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
        'legend.fontsize': 9, 'axes.spines.top': False, 'axes.spines.right': False,
        'axes.linewidth': .8, 'pdf.fonttype': 42, 'ps.fonttype': 42,
        'savefig.dpi': 400, 'axes.axisbelow': True,
    })
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.7))
    fig.subplots_adjust(left=.115, right=.98, bottom=.13, top=.88, wspace=.32, hspace=.48)
    x = np.arange(len(GRIDS))
    for ax, relative, title in zip(axes[0], (False, True), ('(a) Profiled runtime', '(b) Fraction of profiled time')):
        values = 100*phases/totals[:, None] if relative else phases
        bottom = np.zeros(len(GRIDS))
        for k, (label, color) in enumerate(zip(PHASE_LABELS, PHASE_COLORS)):
            ax.bar(x, values[:, k], bottom=bottom, width=.70, color=color, label=label, linewidth=0)
            bottom += values[:, k]
        ax.set(title=title, xlabel='Grid size', ylabel='Profiled solver time (%)' if relative else 'Profiled solver time (s)')
        ax.set_xticks(x, GRIDS)
        ax.set_ylim(0, 100 if relative else max(totals)*1.07)
        ax.yaxis.set_major_locator(MultipleLocator(20 if relative else 50))
        ax.grid(axis='y', color='0.89', lw=.65)
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.52,.993), ncol=3, frameon=False, columnspacing=1.6, handlelength=1.5)

    c, d = axes[1]
    for i,g in enumerate(GRIDS):
        t, fraction, reserved = records[g]
        c.plot(t, fraction, color=GRID_COLORS[i], ls=STYLES[i], marker=MARKERS[i], ms=3.4, lw=1.55, label=g)
    # 1M and 2M are identical in the supplied reserved-memory records. Draw
    # overlapping series with distinct markers at alternating annual samples.
    for i,g in enumerate(GRIDS):
        t, _, reserved = records[g]
        d.step(t, reserved, where='post', color=GRID_COLORS[i], ls=STYLES[i], lw=1.65)
        d.plot(t, reserved, ls='none', marker=MARKERS[i], color=GRID_COLORS[i], ms=3.4,
               markevery=(i%5,5), markerfacecolor='white', markeredgewidth=.9)
    for ax in (c,d):
        ax.axvline(10, color='.45', ls='--', lw=.85, zorder=0)
        ax.set(xlim=(0,20), xlabel='Time (years)')
        ax.xaxis.set_major_locator(MultipleLocator(5))
        ax.grid(axis='y', color='0.89', lw=.65)
    c.set(title='(c) Allocated block fraction', ylabel='Allocated blocks (%)', ylim=(0, max(max(r[1]) for r in records.values())*1.12))
    c.yaxis.set_major_locator(MultipleLocator(4))
    d.set(title='(d) Reserved transport storage', ylabel='Reserved memory (MiB)', ylim=(0, max(max(r[2]) for r in records.values())*1.15))
    d.yaxis.set_major_locator(MultipleLocator(2))
    handles, labels = c.get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.52,.025), ncol=5, frameon=False, columnspacing=1.5, handlelength=2.1)
    for ext in ('.pdf', '.png'):
        target = out.with_suffix(ext)
        fig.savefig(target, bbox_inches='tight', pad_inches=.08, facecolor='white')
        print('Saved:', target)
    plt.close(fig)
    print('PCG fraction (%):', np.round(100*phases[:,1]/totals,2))
    print('Block activation fraction (%):', np.round(100*phases[:,3]/totals,2))


if __name__ == '__main__':
    main()
