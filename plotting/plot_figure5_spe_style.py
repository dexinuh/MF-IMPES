#!/usr/bin/env python3
"""Figure 5: annual Kimberlina inter-solver agreement (compressible hydrostatic).
Run from the repository root. Requires NumPy and Matplotlib.
Memory-map the comparison arrays to limit RAM use.
"""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter, MultipleLocator

BASE = Path('results')
DAYS = np.arange(1, 21, dtype=float)*365.


def load_metadata(path):
    with np.load(path, allow_pickle=False) as f:
        return (np.asarray(f['times_days']).ravel(), np.asarray(f['p0_bar']),
                tuple(float(np.asarray(f[k]).ravel()[0]) for k in ('dx','dy','dz')))


def annual_indices(times, path):
    indices = []
    for day in DAYS:
        hit = np.flatnonzero(np.isclose(times, day, rtol=0, atol=1e-6))
        if len(hit) != 1:
            raise ValueError(f'{path}: expected one snapshot for day {day:g}, found {len(hit)}')
        indices.append(int(hit[0]))
    return indices


def unpack_fields(path, temp, label):
    arrays = []
    with ZipFile(path) as z:
        for field in ('pressure_bar','saturation'):
            target = Path(temp)/f'{label}_{field}.npy'
            with z.open(field+'.npy') as src, target.open('wb') as dst:
                shutil.copyfileobj(src, dst, length=8*1024*1024)
            arrays.append(np.load(target, mmap_mode='r', allow_pickle=False))
    return arrays


def errors(d):
    return float(np.sqrt(np.mean(d*d))), float(np.mean(np.abs(d)))


def metrics(tp, jp, threshold, scratch):
    tt, t0, tg = load_metadata(tp)
    jt, j0, jg = load_metadata(jp)
    ti, ji = annual_indices(tt,tp), annual_indices(jt,jp)
    if t0.ndim != 3 or t0.shape != j0.shape or not np.allclose(tg,jg,rtol=0,atol=1e-9):
        raise ValueError('Grid shape or spacing mismatch')
    if not np.isfinite(t0).all() or not np.isfinite(j0).all():
        raise ValueError('Nonfinite initial pressure')
    initial_diff = float(np.max(np.abs(t0-j0)))
    if initial_diff > 1e-8:
        raise ValueError(f'Initial pressure mismatch: {initial_diff:g} bar')
    z = (np.arange(t0.shape[0])+0.5)*tg[2]
    expected = 100.-np.log1p(-4.4e-5*1000.*9.80665e-5*z)/4.4e-5
    if not np.allclose(t0,expected[:,None,None],rtol=0,atol=1e-7):
        raise ValueError('Expected compressible hydrostatic initialization; check input paths')
    print(f'Max initial pressure difference: {initial_diff:.9g} bar')
    print(f'Grid (z,y,x): {t0.shape}, {t0.size:,} cells; S > {threshold:g}')
    rows = []
    # Four uncompressed 20-year FP64 arrays need about 1.2 GiB scratch for 2M cells.
    with TemporaryDirectory(prefix='figure5_', dir=scratch) as temp:
        P,S = unpack_fields(tp,temp,'taichi')
        Q,T = unpack_fields(jp,temp,'jutul')
        for p,s,times in ((P,S,tt),(Q,T,jt)):
            if p.shape != (len(times),*t0.shape) or s.shape != p.shape:
                raise ValueError(f'Unexpected field shape: {p.shape}, {s.shape}')
        for day,i,j in zip(DAYS,ti,ji):
            a,b,c,d = [np.asarray(x,dtype=np.float64) for x in (P[i],Q[j],S[i],T[j])]
            if not all(np.isfinite(x).all() for x in (a,b,c,d)):
                raise ValueError(f'Nonfinite values at day {day:g}')
            m,n = c>threshold,d>threshold
            u=m|n; n_union=int(np.count_nonzero(u)); n_inter=int(np.count_nonzero(m&n))
            pr,pa=errors(a-b); sr,sa=errors(c-d)
            ur,ua=errors((c-d)[u]) if n_union else (float('nan'),float('nan'))
            rows.append(dict(day=int(day),year=int(day/365),plume_iou_pct=100*n_inter/n_union if n_union else float('nan'),
                pressure_rmse_bar=pr,pressure_mae_bar=pa,full_grid_s_rmse=sr,full_grid_s_mae=sa,
                plume_union_s_rmse=ur,plume_union_s_mae=ua,plume_union_cells=n_union,plume_intersection_cells=n_inter,
                taichi_min_s=float(c.min()),taichi_max_s=float(c.max()),taichi_cells_below_zero=int(np.count_nonzero(c<0)),taichi_cells_above_one=int(np.count_nonzero(c>1)),
                jutul_min_s=float(d.min()),jutul_max_s=float(d.max()),jutul_cells_below_zero=int(np.count_nonzero(d<0)),jutul_cells_above_one=int(np.count_nonzero(d>1))))
            print(f'Year {int(day/365):2d}: IoU={rows[-1]["plume_iou_pct"]:.4f}%  P RMSE={pr:.8g} bar  S RMSE={sr:.8g}  Union S RMSE={ur:.8g}')
        del P,S,Q,T
    return rows


def plot(rows, out):
    """Match the published-manuscript SPE10 four-panel metrics layout."""
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator, ScalarFormatter, MultipleLocator
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Liberation Sans', 'Arial', 'DejaVu Sans'],
        'font.size': 9, 'axes.labelsize': 9.5, 'axes.titlesize': 10,
        'axes.linewidth': .8, 'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5,
        'xtick.direction': 'out', 'ytick.direction': 'out',
        'xtick.major.size': 3.5, 'ytick.major.size': 3.5,
        'mathtext.fontset': 'dejavusans', 'pdf.fonttype': 42, 'ps.fonttype': 42,
        'savefig.facecolor': 'white', 'figure.facecolor': 'white',
    })
    # Explicit spacing keeps both columns' scientific notation separate from
    # the left-aligned panel letters and the shared legend.
    fig, axs = plt.subplots(2, 2, figsize=(8.4, 5.5), sharex=False)
    fig.subplots_adjust(left=.13, right=.966, bottom=.12, top=.84,
                        wspace=.60, hspace=.55)
    years = np.asarray([r['year'] for r in rows], dtype=float)
    vals = lambda key: np.asarray([r[key] for r in rows], dtype=float)
    blue, orange, gray = '#0072B2', '#D55E00', '#555555'
    rmse_style = dict(color=blue, marker='o', linestyle='-', linewidth=1.15,
                      markersize=3.1, markerfacecolor='white', markeredgewidth=.8)
    mae_style = dict(color=orange, marker='s', linestyle='--', linewidth=1.15,
                     markersize=3.1, markerfacecolor='white', markeredgewidth=.8)
    ax = axs[0, 0]
    ax.plot(years, vals('plume_iou_pct'), **rmse_style)
    ax.set_ylabel('3D plume IoU (%)')
    finite = vals('plume_iou_pct')[np.isfinite(vals('plume_iou_pct'))]
    low = max(0, float(finite.min()) - 1.0) if finite.size else 0
    ax.set_ylim(low, 100.5)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))

    for ax, label, k1, k2 in [
        (axs[0,1], 'Pressure error (bar)', 'pressure_rmse_bar', 'pressure_mae_bar'),
        (axs[1,0], 'Full-grid saturation error', 'full_grid_s_rmse', 'full_grid_s_mae'),
        (axs[1,1], 'Plume-union saturation error', 'plume_union_s_rmse', 'plume_union_s_mae'),
    ]:
        ax.plot(years, vals(k1), **rmse_style, label='RMSE')
        ax.plot(years, vals(k2), **mae_style, label='MAE')
        ax.set_ylabel(label)
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        formatter = ScalarFormatter(useMathText=True, useOffset=False)
        formatter.set_powerlimits((0, 0))
        ax.yaxis.set_major_formatter(formatter)
        ax.yaxis.set_offset_position('right')
        ax.yaxis.get_offset_text().set_fontsize(8.5)

    for ax, letter in zip(axs.flat, 'abcd'):
        ax.set_title(f'({letter})', loc='left', fontweight='bold', pad=5)
        ax.axvline(10, color=gray, linestyle='--', linewidth=.85, zorder=1)
        ax.set_xlim(0,20.5)
        ax.xaxis.set_major_locator(MultipleLocator(5))
        ax.grid(axis='y', color='#dddddd', linewidth=.6)
        ax.set_axisbelow(True)
        ax.spines[['top','right']].set_visible(False)
    for ax in axs[1]:
        ax.set_xlabel('Time (years)')
    handles = [Line2D([0],[0], **rmse_style, label='RMSE'),
               Line2D([0],[0], **mae_style, label='MAE'),
               Line2D([0],[0],color=gray,linestyle='--',linewidth=.85,
                      label='End of injection')]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.55,.975),
               ncol=3, frameon=False, fontsize=9, handlelength=2.6,
               columnspacing=1.8)
    for ext in ('.pdf','.png'):
        path = out/('fig_kimberlina_metrics'+ext)
        fig.savefig(path, dpi=400, bbox_inches='tight', pad_inches=.08)
        print('Saved',path)
    plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--taichi',type=Path,default=BASE/'hydro_taichi/taichi_comparison_data_3d.npz')
    ap.add_argument('--jutul',type=Path,default=BASE/'hydro_jutul/jutul_comparison_data_3d_fullgpu.npz')
    ap.add_argument('--out-dir',type=Path,default=Path('analysis/kimberlina'))
    ap.add_argument('--plot-only', action='store_true', help='Reuse the existing metrics CSV; do not read the NPZ files')
    ap.add_argument('--threshold',type=float,default=.01)
    ap.add_argument('--scratch',type=Path,default=None,help='Temporary extraction directory (needs ~1.2 GiB free for 2M case); defaults to system TMPDIR')
    args=ap.parse_args()
    if not 0<=args.threshold<1: ap.error('threshold must be in [0,1)')
    args.out_dir.mkdir(parents=True,exist_ok=True)
    if args.plot_only:
        csvpath = args.out_dir/'kimberlina_compressible_metrics.csv'
        with csvpath.open(newline='') as f:
            rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
        if len(rows) != 20 or [r['year'] for r in rows] != list(range(1,21)):
            raise ValueError('Expected 20 annual metrics rows (years 1--20)')
        plot(rows, args.out_dir)
        return
    scratch=args.scratch or args.out_dir
    scratch.mkdir(parents=True,exist_ok=True)
    rows=metrics(args.taichi,args.jutul,args.threshold,scratch)
    csvpath=args.out_dir/'kimberlina_compressible_metrics.csv'
    with csvpath.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    print('Saved',csvpath)
    plot(rows,args.out_dir)
    peak=max(rows,key=lambda r:r['pressure_rmse_bar'])
    finite=[r['plume_iou_pct'] for r in rows if np.isfinite(r['plume_iou_pct'])]
    summary=[f'Annual snapshots: {len(rows)}',f'Plume threshold: S > {args.threshold:g}',
        f'Annual IoU range: {min(finite):.6f}% to {max(finite):.6f}%' if finite else 'Annual IoU undefined (empty plume union)',
        f'Maximum pressure RMSE: {peak["pressure_rmse_bar"]:.9g} bar (year {peak["year"]})',
        f'Maximum pressure MAE: {max(r["pressure_mae_bar"] for r in rows):.9g} bar']
    for r in (rows[9],rows[19]):
        summary.append(f'Year {r["year"]}: '+', '.join(f'{k}={r[k]:.9g}' for k in ('plume_iou_pct','pressure_rmse_bar','pressure_mae_bar','full_grid_s_rmse','full_grid_s_mae','plume_union_s_rmse','plume_union_s_mae')))
    for name in ('taichi','jutul'):
        summary.append(f'{name}: annual saturation min/max = {min(r[name+"_min_s"] for r in rows):.9g}/{max(r[name+"_max_s"] for r in rows):.9g}; sum of out-of-bound cell-snapshot counts = {sum(r[name+"_cells_below_zero"]+r[name+"_cells_above_one"] for r in rows)}')
    text='\n'.join(summary)+'\n'; print(text); (args.out_dir/'kimberlina_compressible_metrics_summary.txt').write_text(text)

if __name__=='__main__': main()
