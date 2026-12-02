#!/usr/bin/env python3
"""Run a benchmark case and save its configuration."""
import argparse, csv, hashlib, json, os, platform, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]

def read_cases():
    with (ROOT/'config/experiments.csv').open() as f:return list(csv.DictReader(f))
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--case');p.add_argument('--group');p.add_argument('--list',action='store_true');p.add_argument('--index',type=int);p.add_argument('--dry-run',action='store_true');p.add_argument('--smoke',action='store_true',help='Run a two-day smoke test');p.add_argument('--results',type=Path,default=ROOT/'results');p.add_argument('--grid-dir',type=Path,default=ROOT/'data/grids');p.add_argument('--threads',type=int,default=int(os.getenv('SLURM_CPUS_PER_TASK','8')));a=p.parse_args()
    rows=read_cases(); selected=[r for r in rows if (a.case is None or a.case==r['tag']) and (a.group is None or a.group==r['group'])]
    if a.list:
        for i,r in enumerate(selected):print(f"{i:2d} {r['tag']:26s} {r['group']:14s} {r['solver']:7s} {r['kind']}")
        return
    if a.index is not None:
        if not 0<=a.index<len(selected):p.error('Invalid group index')
        selected=[selected[a.index]]
    if len(selected)!=1:p.error('Specify --case TAG or --group GROUP --index N; use --list to inspect available runs')
    r=dict(selected[0]); tag=r['tag']+('_smoke' if a.smoke else '')
    hydro=r['hydrostatic']
    if a.smoke:r.update(days='2',inj='1',report='1',dt='1')
    if a.threads<1:p.error('--threads must be positive')
    if hydro != 'compressible': raise ValueError('The benchmark driver supports compressible hydrostatic initialization')
    grid_dir=a.grid_dir
    data=(grid_dir/('spe10.npz' if r['case']=='spe10' else f"kimberlina_{r['case']}.npz")).resolve();out=(a.results/tag).resolve()
    with np.load(data,allow_pickle=False) as d:
        nx,ny,nz=[int(d[k].item()) for k in ('nx','ny','nz')]; dz=float(d['dz'].item())
        from prepare_inputs import hydrostatic
        if hydro=='compressible' and ('p0_bar_z' not in d or not np.allclose(d['p0_bar_z'],hydrostatic(nz,dz),rtol=0,atol=1e-9)):raise ValueError('Grid lacks shared compressible p0; run prepare_inputs.py')
        if r['case']=='spe10':well=list(map(int,d['well_ijk0']));rate=float(d['injection_rate_tpy'].item())
        else:well=[nx//2,ny//2,int(nz*.70),int(nz*.72)];rate=500000.
    w=[]
    for k,v in zip(('well-i','well-j','well-k-start','well-k-end'),well):w.extend(['--'+k,str(v)])
    env=dict(os.environ, PYTHONUNBUFFERED='1', MPLBACKEND='Agg', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', GKSwstype='100', GKS_WSTYPE='100', PAPER_BACKEND='gpu', JUTUL_SAMPLE_MEMORY='1' if r['kind']=='memory' else '0')
    if r['solver']=='taichi':
        src=ROOT/'src/taichi_kimberlina.py';cmd=[os.getenv('PAPER_PYTHON',sys.executable),str(src),'--input',str(data),'--out',str(out),'--arch','cuda','--threads',str(a.threads),'--days',r['days'],'--injection-days',r['inj'],'--comparison-interval-days',r['report'],'--pressure-dt',r['dt'],'--tol',r['tol'],'--max-iters','2000','--hydrostatic',hydro,'--storage','compact','--block-size','8','--compact-capacity','128','--pcg-mode','fused','--source-storage','list','--halo-mode','coarse','--injection-rate',str(rate),'--no-save-states','--no-plots','--log-every','365',*w]
        if r['kind']=='memory':cmd+=['--sample-memory']
        if r['kind']=='profile':cmd+=['--profile','--no-comparison']
        expected=['summary.json','co2_mass_budget.csv']+([] if r['kind']=='profile' else ['taichi_comparison_data_3d.npz'])
    else:
        src=ROOT/'src/jutul_kimberlina.jl';julia=os.getenv('JULIA_BIN','julia');project=Path(os.getenv('JUTUL_PROJECT',str(ROOT/'environment/jutul'))).expanduser().resolve()
        if not a.dry_run and (not shutil.which(julia) or not (project/'Project.toml').is_file()):p.error('Julia or Julia project missing; follow README installation')
        cmd=[julia,'--startup-file=no',f'--project={project}',f'--threads={a.threads}',str(src),str(data),'--arch','gpu','--days',r['days'],'--injection-days',r['inj'],'--report-days',r['report'],'--rtol','1e-7','--rate',str(rate),*w]
        expected=['jutul_run_stats.csv','jutul_comparison_data_3d_fullgpu.npz']
    record={'experiment':r,'smoke':a.smoke,'input':str(data),'input_sha256':digest(data),'source_sha256':digest(src),'source':str(src.relative_to(ROOT)),'command':cmd,'grid':[nx,ny,nz],'well_ijk0':well,'injection_rate_tpy':rate,'hydrostatic':hydro,'protocol':'compressible','backend':'gpu','host':platform.node(),'slurm_job_id':os.getenv('SLURM_JOB_ID'),'start_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
    if a.dry_run:print(json.dumps(record,indent=2));return
    out.mkdir(parents=True,exist_ok=False)
    (out/'run_record.json').write_text(json.dumps(record,indent=2));print('Running',tag,flush=True)
    start=time.perf_counter()
    with (out/'console.log').open('w') as log:rc=subprocess.run(cmd,cwd=out,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
    record.update(exit_code=rc,process_wall_seconds=time.perf_counter()-start,end_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    (out/'run_record.json').write_text(json.dumps(record,indent=2))
    if rc:raise RuntimeError(f'{tag}: exit {rc}; inspect {out}/console.log')
    for name in expected:
        if not (out/name).is_file():raise FileNotFoundError(out/name)
    if r['solver']=='taichi':
        s=json.loads((out/'summary.json').read_text());record['solver_reported_seconds']=s['solver_wall_s'];record['timing_source']='solver_wall_s (post warm-up)'
        if s['config']['hydrostatic']!=hydro or s['pcg_exit_counts'].get('max_iters',0):raise RuntimeError('Unexpected hydrostatic mode or PCG iteration cap')
    else:
        with (out/'jutul_run_stats.csv').open() as f:s=next(csv.DictReader(f))
        record['solver_reported_seconds']=float(s['simulation_call_seconds']);record['timing_source']='simulation_call_seconds (simulate_reservoir elapsed time)'
    (out/'run_record.json').write_text(json.dumps(record,indent=2));(out/'SUCCESS').write_text('completed\n');print('Completed',out)
if __name__=='__main__':main()
