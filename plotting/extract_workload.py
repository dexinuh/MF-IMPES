#!/usr/bin/env python3
"""Extract block activity and stage timings from benchmark summaries."""
import argparse,csv,json,subprocess,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SIZES=['0p5M','1M','2M','4M','8M']; LABELS=['0.5M','1M','2M','4M','8M']
PHASES=['pressure_setup','pressure_solve','cfl','activation','transport']
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'savefig.dpi':300})

def read(p): return json.loads(p.read_text())
def csvwrite(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def save(fig,path):
    for ext in ['pdf','png']: fig.savefig(path.with_suffix('.'+ext),bbox_inches='tight')
    plt.close(fig)

def blocks(root,out):
    rows=[]; final=[]; fig,ax=plt.subplots(1,2,figsize=(9,3.5),layout='constrained')
    for size,label in zip(SIZES,LABELS):
        d=read(root/'results'/f'scale_{size}_taichi'/'summary.json'); c=d['config']; n=c['Nx']*c['Ny']*c['Nz']; dense=32*n/2**20
        records=sorted(d['activity'],key=lambda r:r['day']); assert records[0]['day']==0 and records[-1]['day']==c['total_days']
        assert all(r['allocated_blocks']<=r['capacity_blocks'] for r in records)
        assert all(b['day']>a['day'] for a,b in zip(records,records[1:]))
        for r in records:
            packed=r['transport_reserved_array_MiB']
            rows.append(dict(grid=label,cells=n,day=r['day'],years=r['day']/365,allocated_blocks=r['allocated_blocks'],possible_blocks=r['possible_blocks'],allocated_block_fraction=r['allocated_block_fraction'],capacity_blocks=r['capacity_blocks'],capacity_block_fraction=r['capacity_block_fraction'],payload_MiB=r['transport_field_payload_MiB'],reserved_MiB=packed,theoretical_full_grid_MiB=dense,transport_array_reduction_pct=100*(1-packed/dense)))
        r=records[-1]; packed=r['transport_reserved_array_MiB']
        final.append(dict(grid=label,cells=n,solver_wall_s=d['solver_wall_s'],pressure_steps=d['pressure_steps'],total_pcg_iterations=d['total_pcg_iterations'],mean_pcg_iterations=d['total_pcg_iterations']/d['pressure_steps'],transport_substeps=d['transport_substeps'],allocated_blocks=r['allocated_blocks'],possible_blocks=r['possible_blocks'],allocated_block_pct=100*r['allocated_block_fraction'],capacity_blocks=r['capacity_blocks'],capacity_block_pct=100*r['capacity_block_fraction'],reserved_MiB=packed,theoretical_full_grid_MiB=dense,transport_array_reduction_pct=100*(1-packed/dense),max_recorded_reserved_MiB=max(x['transport_reserved_array_MiB'] for x in records)))
        t=np.array([r['day']/365 for r in records]); ax[0].plot(t,[100*r['allocated_block_fraction'] for r in records],label=label,marker='o',ms=2.5); ax[1].step(t,[r['transport_reserved_array_MiB'] for r in records],where='post',label=label)
    csvwrite(out/'block_activity.csv',rows); csvwrite(out/'workload_storage.csv',final)
    ax[0].set(ylabel='Allocated blocks (%)',xlabel='Time (years)',title='(a) Allocated block fraction'); ax[1].set(ylabel='Reserved transport arrays (MiB)',xlabel='Time (years)',title='(b) Packed transport storage')
    for a in ax: a.axvline(10,color='0.6',ls='--',lw=.8); a.set_xlim(0,20); a.grid(axis='y',alpha=.18); a.legend(frameon=False,ncol=2,fontsize=8)
    save(fig,out/'fig_block_activity')
    print('Block activity and workload written from timing runs.')

def profile(root,out):
    rows=[]
    for size,label in zip(SIZES,LABELS):
        p=root/'results'/f'profile_{size}'
        if not (p/'SUCCESS').is_file(): raise FileNotFoundError(f'Missing completed profiling case: {p}')
        d=read(p/'summary.json'); b=read(root/'results'/f'scale_{size}_taichi'/'summary.json'); c=d['config']; bc=b['config']
        for k in ('Nx','Ny','Nz','dx','dy','dz','wells','pressure_dt','pressure_tol','pressure_max_iters','total_days','injection_days','hydrostatic','storage','pcg_mode','halo_mode','source_storage','block_size','compact_capacity','log_every'):
            if c[k]!=bc[k]: raise ValueError(f'{size}: baseline mismatch in {k}')
        if not c['profile']: raise ValueError(f'{size}: --profile disabled')
        s={k:float(d['measured_phase_seconds'][k]) for k in PHASES}; total=float(d['solver_wall_s']); other=total-sum(s.values())
        if not all(np.isfinite(v) and v>=0 for v in s.values()) or total<=0 or other<0 or sum(s.values())==0: raise ValueError(f'{size}: inconsistent phase timing')
        rows.append(dict(grid=label,baseline_solver_wall_s=b['solver_wall_s'],profiled_solver_wall_s=total,**s,other=other,profile_to_baseline_ratio=total/b['solver_wall_s'],baseline_pcg_iterations=b['total_pcg_iterations'],profile_pcg_iterations=d['total_pcg_iterations'],baseline_transport_substeps=b['transport_substeps'],profile_transport_substeps=d['transport_substeps']))
    csvwrite(out/'runtime_breakdown.csv',rows)
    fig,axs=plt.subplots(1,2,figsize=(10,3.8),layout='constrained'); colors=['#4575a0','#74a9cf','#d5a34a','#7a9a83','#9a78a0','#b4b4b4']; names=['Pressure setup','PCG solve','CFL','Block activation','Transport','Other / overhead']; x=np.arange(5)
    for ax,relative in zip(axs,[False,True]):
        bottom=np.zeros(5)
        for k,name,color in zip(PHASES+['other'],names,colors):
            v=np.array([r[k] for r in rows]); v=v/np.array([r['profiled_solver_wall_s'] for r in rows])*100 if relative else v
            ax.bar(x,v,bottom=bottom,label=name,color=color,width=.7); bottom+=v
        ax.set_xticks(x,LABELS); ax.set_xlabel('Grid size'); ax.set_ylabel('Profiled solver time (%)' if relative else 'Profiled solver time (s)'); ax.set_title('(b) Fraction of profiled time' if relative else '(a) Profiled runtime'); ax.grid(axis='y',alpha=.18)
    axs[1].legend(frameon=False,fontsize=8,loc='upper left',bbox_to_anchor=(1,1)); save(fig,out/'fig_runtime_breakdown')
    print('Stage timings written from profiling runs.')


def main():
    p=argparse.ArgumentParser(description="Extract annual block activity and profiled runtime from current benchmark runs")
    p.add_argument('--root',type=Path,default=Path('.'))
    p.add_argument('--outdir',type=Path,default=Path('analysis/workload'))
    args=p.parse_args(); root=args.root.resolve(); out=args.outdir.resolve(); out.mkdir(parents=True,exist_ok=True)
    blocks(root,out); profile(root,out)
if __name__=='__main__': main()
