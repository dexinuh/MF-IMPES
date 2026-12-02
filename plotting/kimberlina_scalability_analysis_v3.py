#!/usr/bin/env python3
"""Analyze Kimberlina GPU scaling and memory runs.
Run from the repository root. Requires NumPy, Matplotlib and Pillow.
Runtime fields: Taichi solver_wall_s and Jutul simulation_call_seconds.
Memory comes from the memory_* runs. The default host metric is peak RSS
at output export for Taichi and simulation end for Jutul. Host-memory
reductions use matched sampling windows. OOM status comes from failure logs.
"""
import argparse, csv, json, math, re, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

GRIDS=[('0.5M',(126,63,63)),('1M',(159,79,79)),('2M',(200,100,100)),('4M',(252,126,126)),('8M',(317,159,159))]
BLUE='#0072B2'; ORANGE='#D55E00'
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Liberation Sans','DejaVu Sans'],
    'font.size':8.5,'axes.labelsize':8.5,'xtick.labelsize':7.5,'ytick.labelsize':7.5,
    'legend.fontsize':8,'axes.linewidth':.7,'lines.linewidth':1.2,'pdf.fonttype':42,'ps.fonttype':42,
    'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white','figure.facecolor':'white'})

def num(v):
    try:
        x=float(v)
        return x if math.isfinite(x) and x>0 else None
    except (ValueError,TypeError): return None

def require(ok,msg):
    if not ok: raise ValueError(msg)

def near(a,b):
    return math.isclose(float(a),float(b),rel_tol=1e-9,abs_tol=1e-9)

def readcsv(p):
    with p.open(newline='',encoding='utf-8-sig') as f: return list(csv.DictReader(f))

def folder(root,kind,label,solver):
    aliases=[label] if label!='0.5M' else ['0.5M','0p5M','0P5M','0_5M','05M','500k','500K']
    matches=[root/f'{kind}_{a}_{solver}' for a in aliases if (root/f'{kind}_{a}_{solver}').is_dir()]
    if len(matches)>1: raise ValueError(f'Ambiguous {kind} {label} {solver}: {matches}')
    return matches[0] if matches else root/f'{kind}_{label}_{solver}'

def logtext(d):
    p=d/'console.log'
    return p.read_text(errors='replace') if p.is_file() else ''

def final_failure(log):
    if re.search(r'OutOfGPUMemory|CUDA_ERROR_OUT_OF_MEMORY|CUDA out of memory|GPU out of memory',log,re.I): return 'explicit GPU OOM message'
    n=len(re.findall(r'failed to converge',log,re.I))
    if n: return f'{n} convergence-failure messages; final cause not inferred'
    return 'no completed record; inspect job log'

def read_run(d,solver,dims):
    log=logtext(d); cells=math.prod(dims)
    p=d/('summary.json' if solver=='taichi' else 'jutul_run_stats.csv')
    r=dict(path=str(d),status='missing' if not d.is_dir() else 'no_completed_record',reason=final_failure(log),
           timing_s=None,gpu_mib=None,host_sampled_mib=None,host_lifetime_mib=None,timing_source=None,gpu_source=None,host_source=None,host_lifetime_source=None,
           timing_scope=None,backend='unverified',timing_sampled=False,host_scope=None,available_small_files='; '.join(x.name for x in sorted(d.glob('*')) if x.is_file() and x.suffix.lower() in ('.csv','.json','.log','.txt')))
    if not p.is_file(): return r
    try:
        if solver=='taichi':
            s=json.loads(p.read_text()); c=s['config']
            require(tuple(int(c[k]) for k in ('Nx','Ny','Nz'))==dims,'grid mismatch')
            require(near(c['total_days'],7300) and near(c['injection_days'],3650),'duration mismatch')
            require(near(c['pressure_dt'],1) and near(c['pressure_tol'],1e-7),'pressure settings mismatch')
            require(c.get('storage')=='compact' and c.get('pcg_mode')=='fused','not compact/fused')
            require(not c.get('profile',False),'kernel profiling enabled')
            require(near(s['mass_budget']['day'],7300),'final mass ledger not at day 7300')
            require(int(s['pressure_steps'])==7300,'unexpected pressure-step count')
            require(not int(s.get('pcg_exit_counts',{}).get('max_iters',0)),'PCG iteration cap reached')
            require(not re.search(r'Starting on arch\s*=\s*(x64|cpu|arm64)',log,re.I),'CPU backend')
            if re.search(r'Starting on arch\s*=\s*(cuda|gpu)',log,re.I): r['backend']='gpu'
            r.update(timing_s=num(s['solver_wall_s']),timing_source=f'{p}:solver_wall_s',timing_scope='post-warm-up solver clock; output excluded',
                gpu_mib=num(s.get('sampled_process_GPU_peak_MiB')),host_sampled_mib=num(s.get('sampled_solver_peak_RSS_MiB')),
                host_lifetime_mib=num(s.get('process_lifetime_peak_RSS_MiB')),gpu_source=f'{p}:sampled_process_GPU_peak_MiB',
                host_source=f'{p}:sampled_solver_peak_RSS_MiB',host_lifetime_source=f'{p}:process_lifetime_peak_RSS_MiB',
                host_scope='solver-window sampled RSS',timing_sampled=bool(s.get('GPU_memory_samples',0)) or (d/'memory_samples.csv').is_file())
            # Sample trace is from the same solver-window sampler.
            trace=d/'memory_samples.csv'
            if trace.is_file():
                rows=readcsv(trace)
                for k,col,src in [('gpu_mib','gpu_mib','gpu_source'),('host_sampled_mib','host_rss_mib','host_source')]:
                    vals=[num(x.get(col)) for x in rows]; vals=[v for v in vals if v is not None]
                    if vals:
                        val=max(vals)
                        if r[k] is not None: require(near(r[k],val),f'{col} differs from summary')
                        r[k]=val; r[src]=f'{trace}:{col}'
        else:
            rows=readcsv(p); require(len(rows)==1,'expected exactly one Jutul stats row'); s=rows[0]
            require(int(s['grid_cells'])==cells,'grid mismatch')
            require(near(s['days'],7300) and near(s['injection_days'],3650) and near(s['report_days'],365),'duration/report mismatch')
            require(near(s['linear_rtol'],1e-7),'linear tolerance mismatch')
            require(not re.search(r'Reservoir execution mode:\s*CPU',log,re.I),'CPU backend')
            if re.search(r'Reservoir execution mode:\s*GPU SolveFullyOnDevice',log,re.I): r['backend']='gpu'
            r.update(timing_s=num(s['simulation_call_seconds']),timing_source=f'{p}:simulation_call_seconds',
                timing_scope='elapsed simulate_reservoir call',
                gpu_mib=num(s.get('sampled_process_gpu_peak_mib')),gpu_source=f'{p}:sampled_process_gpu_peak_mib',
                host_lifetime_mib=num(s.get('process_peak_rss_mib')),host_lifetime_source=f'{p}:process_peak_rss_mib',
                timing_sampled=bool(num(s.get('sampled_process_gpu_peak_mib'))))
        require(r['timing_s'] is not None,'invalid elapsed time')
        r['status']='complete';r['reason']=''
    except (OSError,ValueError,KeyError,TypeError) as e:
        r['status']='invalid';r['reason']=str(e)
    return r

# Optional external profiler CSV: only read explicit process RSS and process GPU
# columns; never use system-wide RAM/VRAM or reserved field payload estimates.
def external_profile(d,r):
    paths=[]
    for p in sorted(d.glob('*.csv')):
        if p.name in ('memory_samples.csv','jutul_run_stats.csv','co2_mass_budget.csv'): continue
        if not re.search(r'memory|rss|vram|profil',p.name,re.I): continue
        with p.open(newline='',encoding='utf-8-sig') as f:
            fields=csv.DictReader(f).fieldnames or []
        lower={k.lower():k for k in fields}
        h=next((lower[k] for k in ('host_rss_mib','process_rss_mib','rss_mib','peak_host_rss_mib','peak_process_rss_mib') if k in lower),None)
        g=next((lower[k] for k in ('gpu_mib','process_gpu_mib','gpu_process_mib','peak_gpu_process_mib','peak_process_gpu_mib','peak_gpu_mib','gpu_vram_mib') if k in lower),None)
        if h and g: paths.append((p,h,g))
    # Accept explicit paired process memory summary JSON if the CSV is absent.
    if not paths:
        for p in sorted(d.glob('*memory*.json')):
            try: s=json.loads(p.read_text())
            except (ValueError,OSError): continue
            if not isinstance(s,dict): continue
            lower={k.lower():k for k in s}
            h=next((lower[k] for k in ('peak_host_rss_mib','peak_process_rss_mib','peak_rss_mib') if k in lower),None)
            g=next((lower[k] for k in ('peak_gpu_process_mib','peak_process_gpu_mib','peak_gpu_mib','peak_gpu_vram_mib') if k in lower),None)
            if h and g and num(s[h]) and num(s[g]): paths.append((p,h,g))
    if len(paths)>1:
        print(f'WARN multiple external memory records in {d}; not choosing automatically: {[p.name for p,_,_ in paths]}',file=sys.stderr);return r
    if not paths:return r
    p,h,g=paths[0]; rows=readcsv(p) if p.suffix=='.csv' else [json.loads(p.read_text())]
    hv=[num(x.get(h)) for x in rows]; gv=[num(x.get(g)) for x in rows]
    hv=[x for x in hv if x is not None];gv=[x for x in gv if x is not None]
    if hv and gv:
        r.update(host_sampled_mib=max(hv),gpu_mib=max(gv),host_source=f'{p}:{h}',gpu_source=f'{p}:{g}',host_scope='external process profiler')
    return r

def fmt(x,n=2): return '--' if x is None else f'{x:.{n}f}'
def gib(x):return x/1024 if x is not None else None
def ratio(a,b):return a/b if a is not None and b is not None and b>0 else None

def writecsv(p,rows):
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def plot(rows,out,dpi,host_mode='lifetime'):
    fig,axs=plt.subplots(2,2,figsize=(190/25.4,125/25.4))
    fig.subplots_adjust(left=.105,right=.985,bottom=.10,top=.86,wspace=.36,hspace=.42)
    x=np.arange(len(rows)); labs=[r['grid_label'] for r in rows]
    for ax,letter,field,ylabel in zip(axs.flat,'abcd',('time_s','gpu_gib','host_gib','speedup'),('Solver execution time (s)','Peak GPU memory (GiB)','Peak host memory (GiB)','Speedup (×)')):
        ax.set_xticks(x,labs);ax.set_xlim(-.22,4.23);ax.set_xlabel('Grid size');ax.set_ylabel(ylabel)
        ax.text(.01,1.035,f'({letter})',transform=ax.transAxes,fontweight='bold',fontsize=9)
        ax.grid(axis='y',color='#dedede',lw=.5);ax.set_axisbelow(True)
        if field=='speedup':
            y=np.array([r[field] if r[field] is not None else np.nan for r in rows]);ax.plot(x,y,'o-',color=BLUE,mfc='white',ms=4)
            for i,v in enumerate(y):
                if np.isfinite(v):ax.annotate(f'{v:.2f}',(i,v),xytext=(0,5),textcoords='offset points',ha='center',fontsize=7.5)
            ax.set_ylim(0,max(1,np.nanmax(y)*1.22) if np.isfinite(y).any() else 1)
        else:
            for solver,color,marker,name in [('mf',BLUE,'o','MF-IMPES'),('jutul',ORANGE,'s','Jutul-FIM')]:
                yy=[r[f'{solver}_{field}'] for r in rows]
                ax.plot(x,[v if v is not None else np.nan for v in yy],marker=marker,color=color,ms=4,mfc='white',label=name)
            if field=='time_s':ax.set_yscale('log')
            else:ax.set_ylim(bottom=0)
            if field=='host_gib' and not any(r[f'{s}_{field}'] is not None for r in rows for s in ('mf','jutul')):
                ax.text(.5,.5,'Comparable host memory unavailable',transform=ax.transAxes,ha='center',va='center',fontsize=8,color='#555555')
        status=rows[-1]['jutul_time_status' if field in ('time_s','speedup') else 'jutul_memory_status']
        if status in ('no_completed_record','oom'):
            ax.text(4,.93,'OOM' if status=='oom' else 'N/C',transform=ax.get_xaxis_transform(),ha='center',va='top',fontsize=7,color=ORANGE)
    handles,labels=axs[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.98),ncol=2,frameon=False)
    out.mkdir(parents=True,exist_ok=True);stem=out/'fig3_scalability'
    fig.savefig(stem.with_suffix('.pdf'),dpi=dpi);fig.savefig(stem.with_suffix('.png'),dpi=dpi)
    with Image.open(stem.with_suffix('.png')) as im:im.convert('RGB').save(stem.with_suffix('.tiff'),compression='tiff_lzw',dpi=(dpi,dpi))
    plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('results'));p.add_argument('--outdir',type=Path,default=Path('analysis/kimberlina_scalability'));p.add_argument('--dpi',type=int,default=600)
    p.add_argument('--allow-unverified-gpu',action='store_true',help='include runs with missing GPU backend metadata after checking the backend');p.add_argument('--host-mode',choices=['sampled','lifetime'],default='lifetime',help='lifetime: recorded process high-water RSS at solver-specific checkpoints (Taichi after export, Jutul before export); sampled: only matched sampling windows')
    p.add_argument('--skip-plot',action='store_true');args=p.parse_args()
    if not args.root.is_dir():p.error(f'result directory not found: {args.root}')
    audit=[]; rows=[]
    for label,dims in GRIDS:
        entry={'grid_label':label,'cells':math.prod(dims),'cells_million':math.prod(dims)/1e6,'nx':dims[0],'ny':dims[1],'nz':dims[2]}
        for solver,short in [('taichi','mf'),('jutul','jutul')]:
            t=read_run(folder(args.root,'scale',label,solver),solver,dims)
            m=read_run(folder(args.root,'memory',label,solver),solver,dims)
            if m['status']=='complete':m=external_profile(Path(m['path']),m)
            for kind,r in [('timing',t),('memory',m)]:
                if r['status']=='complete' and r['backend']!='gpu' and not args.allow_unverified_gpu:r['status']='invalid';r['reason']='GPU backend not verified in console.log'
                if kind=='timing' and r['status']=='complete' and r['timing_sampled']:r['status']='invalid';r['reason']='memory sampling enabled in timing job'
                if r['status']=='no_completed_record' and r['reason']=='explicit GPU OOM message':
                    r['status']='oom'
                audit.append(dict(grid_label=label,solver=solver,job_kind=kind,**r))
                if r['status']!='complete':print(f"{label} {solver} {kind}: {r['status']} ({r['reason']})",file=sys.stderr)
            entry.update({f'{short}_time_status':t['status'],f'{short}_memory_status':m['status'],f'{short}_time_s':t['timing_s'] if t['status']=='complete' else None,
                f'{short}_gpu_mib':m['gpu_mib'] if m['status']=='complete' else None,f'{short}_host_sampled_mib':m['host_sampled_mib'] if m['status']=='complete' else None,
                f'{short}_host_lifetime_mib':m['host_lifetime_mib'] if m['status']=='complete' else None,f'{short}_host_scope':m['host_scope'],
                f'{short}_time_source':t['timing_source'],f'{short}_gpu_source':m['gpu_source'],f'{short}_host_source':m['host_lifetime_source'] if args.host_mode=='lifetime' else m['host_source'],
                f'{short}_host_lifetime_source':m['host_lifetime_source'],
                f'{short}_host_lifetime_scope':('process high-water RSS after comparison export' if solver=='taichi' else 'process high-water RSS at simulation end before comparison export')})
        for short in ('mf','jutul'):
            entry[f'{short}_gpu_gib']=gib(entry[f'{short}_gpu_mib'])
            entry[f'{short}_host_gib']=gib(entry[f'{short}_host_{args.host_mode}_mib'])
        # Calculate sampled host reductions for matching measurement windows.
        if args.host_mode=='sampled' and entry['mf_host_gib'] is not None and entry['jutul_host_gib'] is not None and entry['mf_host_scope']!=entry['jutul_host_scope']:
            print(f'WARN {label}: mismatched host sampling scope; omitting matched host values from figure/table',file=sys.stderr)
            entry['mf_host_gib']=entry['jutul_host_gib']=None
        entry['speedup']=ratio(entry['jutul_time_s'],entry['mf_time_s'])
        for kind in ('gpu','host'):
            rr=ratio(entry[f'mf_{kind}_gib'],entry[f'jutul_{kind}_gib']);entry[f'{kind}_reduction_pct']=None if rr is None else 100*(1-rr)
        if args.host_mode=='lifetime':entry['host_reduction_pct']=None
        rows.append(entry)
    out=args.outdir;out.mkdir(parents=True,exist_ok=True);writecsv(out/'kimberlina_scalability.csv',rows);writecsv(out/'kimberlina_scalability_sources.csv',audit)
    if args.host_mode=='lifetime':print('NOTE: process-lifetime RSS checkpoints differ (Taichi after export, Jutul before export); descriptive values only; no host reduction calculated.',file=sys.stderr)
    # Include recorded host RSS with explicit measurement scope in output metadata.
    lines=[]
    for r in rows:
        a=[f"{r['cells_million']:.3f}"]
        for s in ('mf','jutul'):
            v=r[f'{s}_time_s'];status=r[f'{s}_time_status'];a.append(('OOM' if status=='oom' else 'N/C') if v is None and status in ('no_completed_record','oom') else fmt(v,1))
        a += [fmt(r['speedup']),fmt(r['mf_gpu_gib']),fmt(r['jutul_gpu_gib'])]
        a += [fmt(r['mf_host_gib']),fmt(r['jutul_host_gib'])]
        lines.append(' & '.join(a)+r' \\')
    (out/'scalability_table_rows.tex').write_text('% Host RSS: '+('Taichi after export; Jutul before export (different checkpoints).' if args.host_mode=='lifetime' else 'sampled RSS; matched windows required.')+'\n'+'\n'.join(lines)+'\n')
    for r,line in zip(rows,lines):print(line)
    report={'host_mode':args.host_mode,'timing_note':'MF-IMPES: solver_wall_s; Jutul-FIM: simulation_call_seconds.','host_note':('Process high-water RSS: MF-IMPES after export; Jutul-FIM at simulation end. Host reduction is reported for matched sampling windows.' if args.host_mode=='lifetime' else 'Sampled host RSS uses matched monitoring windows.'),'oom_note':'OOM status is taken from the failure log.','rows':rows,'runs':audit}
    (out/'kimberlina_scalability_summary.json').write_text(json.dumps(report,indent=2))
    if not args.skip_plot:plot(rows,out/'figures',args.dpi,args.host_mode)
    print(f'Finished: {out.resolve()}')

if __name__=='__main__':main()
