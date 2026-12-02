#!/usr/bin/env python3
"""Generate manuscript figures and tables from benchmark outputs."""
import argparse, csv, hashlib, json, os, re, shutil, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
GROUPS={'geometry':(), 'sensitivity':('dt','tol'), 'kimberlina':('validation',), 'scalability':('scale','memory'), 'workload':('scale','profile'), 'spe10':('spe10','spe10_memory')}

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def verify_case(row):
    d=ROOT/'results'/row['tag']; record=d/'run_record.json'
    if not record.is_file(): raise FileNotFoundError(f'Missing run record: {record}')
    r=json.loads(record.read_text())
    if r.get('experiment')!=row or r.get('smoke') or r.get('hydrostatic')!='compressible':
        raise ValueError(f'Unexpected experiment configuration: {d}')
    source=ROOT/r['source']
    if digest(source)!=r['source_sha256']: raise ValueError(f'Source mismatch: {d}')
    input_path=ROOT/'data/grids'/('spe10.npz' if row['case']=='spe10' else f"kimberlina_{row['case']}.npz")
    if digest(input_path)!=r['input_sha256']: raise ValueError(f'Input mismatch: {d}')
    if (d/'SUCCESS').is_file() and r.get('exit_code')==0: return 'complete'
    if row['tag'] in ('scale_8M_jutul','memory_8M_jutul') and r.get('exit_code') not in (None,0):
        log=d/'console.log'
        if log.is_file() and re.search(r'OutOfGPUMemory|CUDA_ERROR_OUT_OF_MEMORY|CUDA out of memory|GPU out of memory',log.read_text(errors='replace'),re.I): return 'oom'
    raise RuntimeError(f'Run incomplete or failed: {d}; inspect console.log')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--group',choices=['all',*GROUPS],default='all');a=p.parse_args()
    os.chdir(ROOT);os.environ['MPLBACKEND']='Agg'
    with (ROOT/'config/experiments.csv').open() as f: rows=list(csv.DictReader(f))
    groups=list(GROUPS) if a.group=='all' else [a.group]
    out=ROOT/'analysis';figs=out/'figures';figs.mkdir(parents=True,exist_ok=True)
    failures={};report={}
    def run(script,*args, capture=None):
        cmd=[sys.executable,str(ROOT/'plotting'/script),*map(str,args)];print('+',*cmd,flush=True)
        if capture:
            with Path(capture).open('w') as f: subprocess.run(cmd,check=True,stdout=f)
        else:subprocess.run(cmd,check=True)
    def copy_fig(path,name):shutil.copy2(path,figs/name)
    for g in groups:
        try:
            required=[r for r in rows if r['group'] in GROUPS[g] and not (g=='workload' and r['solver']=='jutul')]
            statuses={r['tag']:verify_case(r) for r in required}
            report[g]={'runs':statuses,'status':'running'}
            if g=='geometry':
                run('plot_hysteresis_cageo.py','--outdir',figs)
                run('plot_mf_impes_architecture_v3.py','--outdir',figs)
                run('plot_geological_models_3d.py','--kimberlina','data/reservoir_data_3d.npz','--spe10','data/spe10_model2.npz','--outdir',figs)
            elif g=='sensitivity':
                run('extract_sensitivity_adjacent.py','--root','results','--outdir',out/'sensitivity')
            elif g=='kimberlina':
                ta='results/hydro_taichi/taichi_comparison_data_3d.npz';ju='results/hydro_jutul/jutul_comparison_data_3d_fullgpu.npz'
                run('plot_figure4_hydrostatic.py','--taichi',ta,'--jutul',ju,'--out',figs/'fig04_kimberlina.pdf')
                run('plot_figure5_spe_style.py','--taichi',ta,'--jutul',ju,'--out-dir',out/'kimberlina')
                copy_fig(out/'kimberlina/fig_kimberlina_metrics.pdf','fig05_kimberlina_metrics.pdf')
                run('mass_summary.py','results/hydro_taichi/co2_mass_budget.csv',capture=out/'kimberlina/mass_summary.json')
                shutil.copy2('results/hydro_taichi/co2_mass_budget.csv',out/'kimberlina/kimberlina_mass_budget.csv')
            elif g=='scalability':
                run('kimberlina_scalability_analysis_v3.py','--root','results','--outdir',out/'scalability')
                copy_fig(out/'scalability/figures/fig3_scalability.pdf','fig06_scalability.pdf')
            elif g=='workload':
                run('extract_workload.py','--outdir',out/'workload')
                run('plot_workload_storage.py','--analysis-dir',out/'workload','--out',figs/'fig07_workload_storage.pdf')
            elif g=='spe10':
                run('spe10_analysis.py','--root','.','--case-npz','data/grids/spe10.npz','--mask-npz','data/spe10_model2.npz','--outdir',out/'spe10')
                copy_fig(out/'spe10/figures/fig4_spe10_extension.pdf','fig08_spe10.pdf')
                copy_fig(out/'spe10/figures/fig_spe10_metrics.pdf','fig09_spe10_metrics.pdf')
                run('mass_summary.py','results/spe10_taichi/co2_mass_budget.csv',capture=out/'spe10/mass_summary.json')
                shutil.copy2('results/spe10_taichi/co2_mass_budget.csv',out/'spe10/spe10_mass_budget.csv')
            report[g]['status']='complete'
        except Exception as e:
            failures[g]=str(e);report.setdefault(g,{})['status']='failed';report[g]['error']=str(e)
            print(f'{g}: {e}',file=sys.stderr)
    (out/f'analysis_status_{a.group}.json').write_text(json.dumps(report,indent=2)+'\n')
    if failures:sys.exit(1)
if __name__=='__main__':main()
