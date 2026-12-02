#!/usr/bin/env python3
"""Extract adjacent-level sensitivity metrics from completed Kimberlina runs.
Run from the repository root or set --root to the benchmark output directory.
Backend selection uses the run metadata and console log.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import re
import sys
import numpy as np

DT = (5., 2.5, 1., .5, .25)
TOL = (1e-5, 1e-6, 1e-7, 1e-8, 1e-9)
DIMS = (126, 63, 63)
END = 730.
INJ = 365.


def close(a, b):
    return math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-14)


def level(value, levels):
    return next((v for v in levels if close(value, v)), None)


def backend(folder, s):
    # Read backend metadata from the summary.
    for obj in (s, s.get('config', {})):
        for key in ('arch', 'backend', 'device'):
            val = str(obj.get(key, '')).lower()
            if val in ('cuda', 'gpu', 'arch.cuda', 'arch.gpu'):
                return 'gpu'
            if val in ('cpu', 'x64', 'arch.x64', 'arch.cpu', 'arm64'):
                return 'cpu'
    for name in ('console.log',):
        p = folder / name
        if p.is_file():
            with p.open(errors='replace') as f:
                for line in f:
                    m = re.search(r'Starting on arch\s*=\s*(\w+)', line, re.I)
                    if m:
                        return 'gpu' if m[1].lower() in ('cuda','gpu') else 'cpu'
    if re.search(r'(^|[/_\-])cpu([/_\-]|$)', str(folder).lower()):
        return 'cpu'
    return 'unverified'


def discover(root, allow_unverified):
    found = {}
    for p in sorted(root.rglob('summary.json')):
        try:
            s = json.loads(p.read_text())
            c = s['config']
            dims = tuple(int(c[k]) for k in ('Nx','Ny','Nz'))
            if dims != DIMS or not close(c['total_days'], END) or not close(c['injection_days'], INJ):
                continue
            if c.get('storage') != 'compact' or c.get('profile', False):
                continue
            if s.get('GPU_memory_samples', 0) or (p.parent/'memory_samples.csv').exists():
                continue  # Select timing runs.
            d, t = level(c['pressure_dt'], DT), level(c['pressure_tol'], TOL)
            if d is None or t is None or (d != 1. and t != 1e-7):
                continue
            b = backend(p.parent, s)
            if b == 'cpu' or (b != 'gpu' and not allow_unverified):
                print(f'SKIP backend={b}: {p.parent}', file=sys.stderr)
                continue
            steps = int(s['pressure_steps']); iters = int(s['total_pcg_iterations'])
            seconds = float(s['solver_wall_s'])
            if steps != round(END/d) or iters < 0 or not math.isfinite(seconds) or seconds <= 0:
                raise ValueError('invalid timing/iteration fields or pressure step count')
            if int(s.get('pcg_exit_counts', {}).get('max_iters', 0)):
                raise ValueError('PCG reached iteration cap; inspect this run')
            if not (p.parent/'state_final.npz').is_file():
                comp = p.parent / (s.get('comparison_npz') or c.get('comparison_output_file') or 'taichi_comparison_data_3d.npz')
                if not comp.is_file():
                    raise ValueError('no final-state or comparison NPZ')
            found.setdefault((d,t), []).append(dict(path=p.parent.resolve(), summary=s, config=c,
                backend=b, dt=d, tol=t, steps=steps, iters=iters, seconds=seconds))
        except (OSError, ValueError, TypeError, KeyError) as e:
            print(f'SKIP {p}: {e}', file=sys.stderr)
    return found


def choose(found, group, value, overrides):
    key = (value, 1e-7) if group == 'dt' else (1., value)
    candidates = found.get(key, [])
    override = overrides.get((group,value))
    if override is not None:
        candidates = [r for r in candidates if r['path'] == override]
    if len(candidates) == 1:
        return candidates[0]
    # Only use directory names to distinguish duplicate baseline runs if unique.
    if len(candidates) > 1 and override is None:
        aliases = ('dt','timestep','time_step','pressure_dt') if group == 'dt' else ('tol','tolerance','pcg')
        specific = [r for r in candidates if any(re.search(r'(?:^|[_-])'+a+r'(?:[_-]|\d|$)',r['path'].name.lower()) for a in aliases)]
        if len(specific) == 1:
            return specific[0]
    paths = '\n'.join('  '+str(r['path']) for r in candidates)
    raise ValueError(f'{group}={value:g}: expected one completed GPU run, found {len(candidates)}.\n{paths}\nUse --list and, for duplicates, --pick {group}:{value:g}=/full/run/directory')


# Compare physics and implementation settings, not file-output settings.
PHYS = ('Nx','Ny','Nz','dx','dy','dz','total_days','injection_days','rho_w','rho_c','rho_c_surface','mu_w','mu_c','P_top_init','c_w','c_c','p_ref','S_wirr','S_cr_drain','S_cr_imb','n_w','n_c_drain','n_c_imb','wells','storage','block_size','pressure_max_iters','compact_capacity','reuse_pcg_buffer','source_storage','halo_mode','pcg_mode','hydrostatic','bounds_tol','fail_on_bounds','hysteresis_enabled','cfl','cfl_coeff','cfl_coefficient')


def check_config(a,b):
    ca,cb = a['config'], b['config']
    dif = [k for k in PHYS if ca.get(k) != cb.get(k)]
    for k in ('input_sha256','source_sha256'):
        x,y = a['summary'].get(k),b['summary'].get(k)
        if x and y and x != y:
            dif.append(k)
    if dif:
        raise ValueError(f'Configurations differ in {dif}: {a["path"]} vs {b["path"]}')


def load_final(r):
    s,c,folder = r['summary'],r['config'],r['path']
    p = folder/'state_final.npz'
    if p.is_file():
        with np.load(p,allow_pickle=False) as z:
            if not close(z['time_days'].item(), END):
                raise ValueError(f'wrong final time: {p}')
            if str(z['array_order'].item()).replace(' ','') != 'x,y,z':
                raise ValueError(f'unexpected final-state array order: {p}')
            if 'config_json' in z:
                cc = json.loads(str(z['config_json'].item()))
                for key in ('pressure_dt','pressure_tol','total_days','injection_days',*PHYS):
                    if key in c and cc.get(key) != c[key]:
                        raise ValueError(f'stale final-state configuration ({key}): {p}')
            P = np.asarray(z['pressure_bar'],dtype=np.float64)
            S = np.asarray(z['saturation'],dtype=np.float64)
    else:
        p = folder/(s.get('comparison_npz') or c.get('comparison_output_file') or 'taichi_comparison_data_3d.npz')
        with np.load(p,allow_pickle=False) as z:
            idx = np.flatnonzero(np.isclose(z['times_days'], END, rtol=0,atol=1e-8))
            if len(idx) != 1:
                raise ValueError(f'no unique final snapshot: {p}')
            j = int(idx[0])
            P = np.asarray(z['pressure_bar'][j].transpose(2,1,0),dtype=np.float64).copy()
            S = np.asarray(z['saturation'][j].transpose(2,1,0),dtype=np.float64).copy()
    if P.shape != DIMS or S.shape != DIMS or not np.isfinite(P).all() or not np.isfinite(S).all():
        raise ValueError(f'invalid final fields: {p}')
    return P,S,str(p)


def rmse(a,b):
    return float(np.sqrt(np.mean(np.square(a-b),dtype=np.float64)))


def csv_out(path, rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def tex_num(x):
    a,b = f'{x:.3e}'.split('e')
    return '$'+a+r'\times10^{'+str(int(b))+'}$' if x else '0'


def tex_pair(group,a,b):
    if group=='dt': return f'${a:g}\\to{b:g}$'
    return '$10^{'+str(round(math.log10(a)))+'}\\to10^{'+str(round(math.log10(b)))+'}$'


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path('results'))
    ap.add_argument('--outdir',type=Path,default=Path('analysis/sensitivity_adjacent'))
    ap.add_argument('--list',action='store_true',help='list eligible runs without extracting fields')
    ap.add_argument('--allow-unverified-gpu',action='store_true',help='include runs with missing backend metadata after checking the backend')
    ap.add_argument('--pick',action='append',default=[],help='override a duplicate e.g. dt:1=/path/to/run')
    args=ap.parse_args()
    if not args.root.is_dir(): ap.error(f'result directory not found: {args.root}')
    overrides={}
    for spec in args.pick:
        try:
            lhs,path=spec.split('=',1);group,value=lhs.split(':',1)
            vals={'dt':DT,'tol':TOL}[group];v=level(float(value),vals)
            if v is None: raise ValueError('unknown parameter level')
            overrides[group,v]=Path(path).resolve()
        except (ValueError,KeyError) as e: ap.error(f'invalid --pick {spec}: {e}')
    found=discover(args.root,args.allow_unverified_gpu)
    for key,runs in sorted(found.items(),reverse=True):
        for r in runs:
            print(f'dt={key[0]:g} tol={key[1]:g} backend={r["backend"]} time={r["seconds"]:.6f}s  {r["path"]}')
    if args.list: return
    groups={g:[choose(found,g,v,overrides) for v in levels] for g,levels in [('dt',DT),('tol',TOL)]}
    for runs in groups.values():
        for r in runs: check_config(groups['dt'][0],r)
    pairs=[]; runrows=[]
    for group,runs in groups.items():
        values=DT if group=='dt' else TOL
        for r,v in zip(runs,values):
            runrows.append(dict(group=group,value=v,pressure_dt_days=r['dt'],pressure_tol=r['tol'],solver_time_s=r['seconds'],pressure_steps=r['steps'],total_pcg_iterations=r['iters'],mean_pcg_iterations=r['iters']/r['steps'],backend=r['backend'],run_dir=str(r['path'])))
        A=load_final(runs[0])
        for i in range(4):
            a,b=runs[i:i+2]; B=load_final(b)
            row=dict(group=group,parameter=values[i],reference=values[i+1],pressure_rmse_bar=rmse(A[0],B[0]),saturation_rmse=rmse(A[1],B[1]),solver_time_s=a['seconds'],reference_solver_time_s=b['seconds'],mean_pcg_iterations=a['iters']/a['steps'],reference_mean_pcg_iterations=b['iters']/b['steps'],pressure_steps=a['steps'],reference_pressure_steps=b['steps'],state_file=A[2],reference_state_file=B[2])
            pairs.append(row)
            print(f'{group} {values[i]:g} -> {values[i+1]:g}: P RMSE={row["pressure_rmse_bar"]:.9e} bar  S RMSE={row["saturation_rmse"]:.9e}  finer time={b["seconds"]:.6f}s  finer mean PCG={row["reference_mean_pcg_iterations"]:.6f}')
            A=B
    args.outdir.mkdir(parents=True,exist_ok=True)
    csv_out(args.outdir/'sensitivity_adjacent.csv',pairs)
    csv_out(args.outdir/'sensitivity_runs.csv',runrows)
    # Body rows for manuscript; timing and PCG correspond to finer case per pair.
    with (args.outdir/'sensitivity_adjacent_rows.tex').open('w') as f:
        for group in ('dt','tol'):
            label='Pressure time step (days)' if group=='dt' else 'PCG tolerance'
            f.write(r'\multicolumn{5}{@{}l}{\textit{'+label+r'}} \\'+'\n')
            for r in pairs:
                if r['group']!=group: continue
                f.write(' & '.join([tex_pair(group,r['parameter'],r['reference']),tex_num(r['pressure_rmse_bar']),tex_num(r['saturation_rmse']),f'{r["reference_solver_time_s"]:.2f}',f'{r["reference_mean_pcg_iterations"]:.2f}'])+r' \\'+'\n')
            if group=='dt': f.write(r'\midrule'+'\n')
    print(f'\nWrote 8 adjacent comparisons to {args.outdir.resolve()}')

if __name__=='__main__':
    try: main()
    except (ValueError,OSError,KeyError) as e:
        sys.exit(f'ERROR: {e}')
