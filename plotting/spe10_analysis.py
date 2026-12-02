#!/usr/bin/env python3
"""Analyze SPE10 Model 2 comparison fields, active cells and performance runs.
Run from the repository root: python plotting/spe10_analysis.py
Requires NumPy, Matplotlib and Pillow. Outputs PDF/PNG/TIFF and CSV/JSON.
Spatial plots use 4x vertical exaggeration.
"""
import argparse
import re
import math
import sys
import csv
import json
import shutil
import tempfile
import warnings
import zipfile
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.ticker import MaxNLocator, ScalarFormatter
from matplotlib.cm import ScalarMappable
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PIL import Image

DAYS = np.arange(1, 21, dtype=float)*73
SHAPE = (85, 220, 60)  # z,y,x
THRESHOLD = 0.01
STEM = 'fig4_spe10_extension'
SPACING = np.array([6.096, 3.048, 0.6096])
WELL = (27, 40, 43, 54)
VE = 4.0  # explicit vertical exaggeration in both spatial panel groups
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Liberation Sans','DejaVu Sans'],
    'font.size':8.5,'axes.labelsize':8.5,'axes.titlesize':9,'xtick.labelsize':7.5,'ytick.labelsize':7.5,
    'legend.fontsize':8,'axes.linewidth':0.7,'lines.linewidth':1.15,'pdf.fonttype':42,'ps.fonttype':42,
    'savefig.facecolor':'white','figure.facecolor':'white','mathtext.fontset':'dejavusans',
    'axes.spines.top':False,'axes.spines.right':False})
BLUE='#0072B2'; ORANGE='#D55E00'; GREY='#555555'


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def scalar(z, key):
    return np.asarray(z[key]).item()


class Archive:
    """Unpack only two large NPY members to scratch; memory-map the full time series."""
    def __init__(self, path, scratch, tag, expected_shape=SHAPE, expected_days=DAYS):
        self.path=Path(path)
        with np.load(self.path, allow_pickle=False) as z:
            self.days=np.asarray(z['times_days'], dtype=float).ravel()
            self.shape=tuple(int(scalar(z,k)) for k in ('nz','ny','nx'))
            self.spacing=np.array([scalar(z,k) for k in ('dx','dy','dz')], dtype=float)
            self.inj=float(scalar(z,'injection_days')); self.total=float(scalar(z,'total_days'))
            self.j=int(scalar(z,'slice_y_index'))
            self.p0=np.asarray(z['p0_bar'],dtype=np.float64)
        require(self.shape==expected_shape, f'{self.path}: expected z,y,x {expected_shape}, got {self.shape}')
        require(self.days.shape==expected_days.shape and np.allclose(self.days,expected_days,rtol=0,atol=1e-7),f'{self.path}: report times do not match required schedule')
        require(self.p0.shape==self.shape and np.isfinite(self.p0).all(),f'{self.path}: invalid p0')
        require(np.isfinite(self.spacing).all() and (self.spacing>0).all(), 'Invalid spacing')
        require(0<=self.j<self.shape[1], 'Invalid slice index')
        self.fields={}
        with zipfile.ZipFile(self.path) as z:
            for key in ('pressure_bar','saturation'):
                dst=Path(scratch)/f'{tag}_{key}.npy'
                with z.open(key+'.npy') as source, dst.open('wb') as target:
                    shutil.copyfileobj(source,target,length=8*1024*1024)
                a=np.load(dst,mmap_mode='r',allow_pickle=False)
                require(a.shape==(len(self.days),*self.shape),f'{self.path}: invalid {key} shape {a.shape}')
                self.fields[key]=a

    def read(self, key, idx):
        a=np.asarray(self.fields[key][idx], dtype=np.float64)
        require(np.isfinite(a[self.active] if hasattr(self, "active") else a).all(),f'{self.path}: nonfinite {key} at day {self.days[idx]}')
        return a

    def at(self, day):
        ids=np.flatnonzero(np.isclose(self.days,day,rtol=0,atol=1e-7))
        require(len(ids)==1,f'{self.path}: missing/duplicate day {day}')
        return int(ids[0])


def rmse(x):
    return float(np.sqrt(np.mean(np.square(x,dtype=np.float64),dtype=np.float64))) if x.size else float('nan')


def mae(x):
    return float(np.mean(np.abs(x), dtype=np.float64)) if x.size else float("nan")


def calculate_metrics(t,j,active):
    rows=[]
    for n,day in enumerate(t.days):
        pt=t.read('pressure_bar',n); pj=j.read('pressure_bar',n)
        st=t.read('saturation',n); sj=j.read('saturation',n)
        dp=pt-pj; ds=st-sj
        dp_change=(pt-t.p0)-(pj-j.p0)
        mt=(st>THRESHOLD)&active; mj=(sj>THRESHOLD)&active
        union=mt|mj; inter=mt&mj
        nu=int(union.sum()); ni=int(inter.sum())
        rows.append(dict(day=float(day),year=float(day/365),plume_iou_pct=100*ni/nu if nu else float('nan'),
            pressure_rmse_bar=rmse(dp[active]), pressure_mae_bar=mae(dp[active]),
            pressure_change_rmse_bar=rmse(dp_change[active]), pressure_change_mae_bar=mae(dp_change[active]),
            pressure_bias_bar=float(np.mean(dp[active])),
            saturation_rmse=rmse(ds[active]), saturation_mae=mae(ds[active]),
            plume_union_saturation_rmse=rmse(ds[union]), plume_union_saturation_mae=mae(ds[union]),
            plume_cells_mf=int(mt.sum()),plume_cells_jutul=int(mj.sum()),plume_union_cells=nu,
            plume_intersection_cells=ni, saturation_min_mf=float(st[active].min()),saturation_max_mf=float(st[active].max()),
            saturation_min_jutul=float(sj[active].min()),saturation_max_jutul=float(sj[active].max())))
    return rows


def csv_write(path, rows):
    with open(path,'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def save(fig,out,stem,dpi=600):
    # PDF retains text/lines as vector; rasterized data layers use dpi.
    fig.savefig(out/(stem+'.pdf'),dpi=dpi)
    png=out/(stem+'.png'); fig.savefig(png,dpi=dpi)
    with Image.open(png) as im:
        im.convert('RGB').save(out/(stem+'.tiff'),compression='tiff_lzw',dpi=(dpi,dpi))
    plt.close(fig)
    print('Saved',stem,flush=True)


def panel(ax,label):
    fn=ax.text2D if hasattr(ax,'text2D') else ax.text
    fn(0.01,1.025,f'({label})',transform=ax.transAxes,ha='left',va='bottom',fontweight='bold',fontsize=9)


def crop_bounds(fields, spacing):
    # All four plumes share physical bounds. Work in x,y,z, in metres.
    box=[]
    for a in fields:
        k,j,i=np.where(a>THRESHOLD)
        if len(i): box.append(np.array([[i.min(),j.min(),k.min()],[i.max()+1,j.max()+1,k.max()+1]]))
    require(bool(box),'No thresholded plume at either selected time')
    lo=np.min([x[0] for x in box],axis=0)*spacing
    hi=np.max([x[1] for x in box],axis=0)*spacing
    dom=np.asarray(fields[0].shape[::-1])*spacing
    # Ensure room for the well completion, plus consistent margins.
    welllo=np.array([WELL[0]+.5,WELL[1]+.5,WELL[2]])*spacing
    wellhi=np.array([WELL[0]+.5,WELL[1]+.5,WELL[3]+1])*spacing
    lo=np.minimum(lo,welllo); hi=np.maximum(hi,wellhi)
    pad=np.maximum((hi-lo)*0.10,spacing*2)
    return np.maximum(lo-pad,0),np.minimum(hi+pad,dom)


def exposed_faces(s,spacing):
    """Exact cell-face geometry for S>0.01; color each exposed face by its cell S.
    No interpolation, smoothing, resampling, decimation or quantitative clipping.
    Vertices in x,y,z metres, with the depth axis displayed downward.
    """
    m=s>THRESHOLD; pad=np.pad(m,1); nz,ny,nx=m.shape
    neigh=[pad[1:-1,1:-1,:-2],pad[1:-1,1:-1,2:],pad[1:-1,:-2,1:-1],
           pad[1:-1,2:,1:-1],pad[:-2,1:-1,1:-1],pad[2:,1:-1,1:-1]]
    corners=np.array([[[0,0,0],[0,1,0],[0,1,1],[0,0,1]],[[1,0,0],[1,0,1],[1,1,1],[1,1,0]],
       [[0,0,0],[0,0,1],[1,0,1],[1,0,0]],[[0,1,0],[1,1,0],[1,1,1],[0,1,1]],
       [[0,0,0],[1,0,0],[1,1,0],[0,1,0]],[[0,0,1],[0,1,1],[1,1,1],[1,0,1]]],dtype=float)
    verts=[]; vals=[]
    for nb,c in zip(neigh,corners):
        k,j,i=np.where(m & ~nb)
        if len(i):
            verts.append((np.column_stack([i,j,k])[:,None,:]+c[None,:,:])*spacing[None,None,:])
            vals.append(s[k,j,i])
    return (np.concatenate(verts),np.concatenate(vals)) if verts else (np.empty((0,4,3)),np.empty(0))


def plume(ax,s,spacing,bounds,norm,cmap):
    v,c=exposed_faces(s,spacing)
    if len(c):
        pc=Poly3DCollection(v,facecolors=cmap(norm(c)),edgecolors='none',linewidths=0,antialiased=False)
        pc.set_rasterized(True); ax.add_collection3d(pc)
    lo,hi=bounds
    ax.set_xlim(lo[0],hi[0]);ax.set_ylim(lo[1],hi[1]);ax.set_zlim(hi[2],lo[2])
    ax.set_box_aspect((hi-lo)*np.array([1,1,VE]));ax.set_proj_type('ortho'); ax.view_init(elev=23,azim=-60)
    for axis in (ax.xaxis,ax.yaxis,ax.zaxis):
        axis.set_major_locator(MaxNLocator(3)); axis.set_tick_params(pad=0,labelsize=7.5)
        axis.pane.fill=False; axis.pane.set_edgecolor('#BBBBBB')
        axis._axinfo['grid']['linewidth']=0.35
    ax.zaxis.set_major_locator(MaxNLocator(2))
    ax.set_xlabel('x (m)',labelpad=0);ax.set_ylabel('y (m)',labelpad=0);ax.set_zlabel('Depth (m)',labelpad=1)
    x,y=(WELL[0]+.5)*spacing[0],(WELL[1]+.5)*spacing[1]
    z=np.array([WELL[2],WELL[3]+1])*spacing[2]
    ax.plot([x,x],[y,y],z,color='black',lw=1.6)
    ax.plot([x,x],[y,y],z,color='white',lw=0.7)


def spatial_figure(t,j,out,dpi,active):
    states=[]
    for a in (t,j):
        row=[]
        for day in (730,1460):
            idx=a.at(day); s=np.where(active,a.read('saturation',idx),0.0)
            p=a.read('pressure_bar',idx)[:,a.j,:]-a.p0[:,a.j,:]
            row.append((s,np.ma.array(p,mask=~active[:,a.j,:])))
        states.append(row)
    all_s=[s for row in states for s,p in row]
    bounds=crop_bounds(all_s,t.spacing)
    smax=max(1.0,max(float(s.max()) for s in all_s))
    if smax>1.0+1e-6: warnings.warn(f'Saturation above one ({smax:g}); retained in metrics and shared color scale')
    norm_s=Normalize(0,smax); cmap_s=plt.get_cmap('viridis')
    pmax=max(float(np.ma.max(np.abs(p))) for row in states for s,p in row) or 1e-12
    norm_p=TwoSlopeNorm(vmin=-pmax,vcenter=0,vmax=pmax); cmap_p=plt.get_cmap('RdBu_r').copy(); cmap_p.set_bad('#D9D9D9')
    # Use independent groups and an explicit central gutter. The 3-D
    # depth tick labels extend beyond their axes; a single uniform wspace
    # cannot reliably separate them from the pressure axes.
    fig=plt.figure(figsize=(190/25.4,132/25.4))
    gs=fig.add_gridspec(3,5,width_ratios=[1,1,.82,1,1],
        height_ratios=[1,1,.055],left=.075,right=.975,bottom=.095,
        top=.84,hspace=.43,wspace=.24)
    groups=[gs[0,0:2].get_position(fig),gs[0,3:5].get_position(fig)]
    for pos,title in zip(groups,('CO$_2$ saturation (3D)','Pressure change ($x$--$z$)')):
        fig.text((pos.x0+pos.x1)/2,.965,title,ha='center',fontsize=9.5,fontweight='medium')
    fig.text(.5,.914,'Vertical scale exaggerated 4× in all panels',ha='center',fontsize=8,color=GREY)
    for r,row in enumerate(states):
        for c,(s,p) in enumerate(row):
            ax=fig.add_subplot(gs[r,c],projection='3d')
            plume(ax,s,t.spacing,bounds,norm_s,cmap_s)
            # Identical 3-D bounds and camera for all panels. Suppress
            # redundant depth ticks on the first column, keeping the
            # right column as the depth-axis reference for its row.
            if c==0:
                ax.set_zticklabels([]); ax.set_zlabel('')
            else:
                ax.set_zlabel('Depth (m)',labelpad=1)
            if r==0:
                ax.set_title('Year 2' if c==0 else 'Year 4',pad=6)
                ax.set_xlabel(''); ax.set_ylabel('')
            panel(ax,chr(97+r*4+c))
            ax2=fig.add_subplot(gs[r,c+3]); dx,dy,dz=t.spacing; nz,ny,nx=t.shape
            ax2.imshow(p,origin='upper',extent=(0,nx*dx,nz*dz,0),cmap=cmap_p,norm=norm_p,interpolation='nearest',aspect=VE,rasterized=True)
            if r==0: ax2.set_title('Year 2' if c==0 else 'Year 4',pad=6)
            panel(ax2,chr(97+r*4+c+2))
            if r==1: ax2.set_xlabel('x (m)',labelpad=2)
            if c==0: ax2.set_ylabel('Depth (m)',labelpad=2)
            else: ax2.tick_params(labelleft=False)
            ax2.tick_params(axis='both',pad=2)
            ax2.xaxis.set_major_locator(MaxNLocator(3)); ax2.yaxis.set_major_locator(MaxNLocator(4))
            # Mark the full completion interval (zero-based layers 43--54).
            xx=(WELL[0]+.5)*dx
            ax2.plot([xx,xx],[WELL[2]*dz,(WELL[3]+1)*dz],color='black',lw=1.7)
            ax2.plot([xx,xx],[WELL[2]*dz,(WELL[3]+1)*dz],color='white',lw=.8)
        pos=gs[r,0].get_position(fig)
        fig.text(.018,(pos.y0+pos.y1)/2,('MF-IMPES','Jutul-FIM')[r],rotation=90,ha='center',va='center',fontsize=9,fontweight='medium')
    for sl,norm,cmap,label in [(slice(0,2),norm_s,cmap_s,'CO$_2$ saturation'),(slice(3,5),norm_p,cmap_p,'Pressure change (bar)')]:
        cax=fig.add_subplot(gs[2,sl]); cb=fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),cax=cax,orientation='horizontal'); cb.set_label(label,labelpad=2);cb.ax.tick_params(labelsize=7.5,pad=2)
        cb.locator=MaxNLocator(5); cb.update_ticks()
    save(fig,out,STEM,dpi)
    return {'plume_view_bounds_m_xyz':[bounds[0].tolist(),bounds[1].tolist()], 'saturation_display_max':smax,'pressure_change_color_limit_bar':pmax, 'plume_vertical_exaggeration':VE,'pressure_vertical_exaggeration':VE, 'pressure_slice_plane':'xz', 'pressure_slice_j_zero_based':int(t.j), 'pressure_slice_y_m':float((t.j+0.5)*t.spacing[1])}


def time_axis(ax,inj=2):
    ax.axvline(inj,color=GREY,ls='--',lw=.85,zorder=1)
    ax.set_xlim(0,4); ax.set_xticks([0,1,2,3,4]);ax.set_xlabel('Time (years)')
    ax.grid(axis='y',color='#DDDDDD',lw=.45);ax.set_axisbelow(True)


def metrics_figure(rows,out,dpi):
    # A single composite figure; MAE and RMSE share the same axes and units.
    fig,axs=plt.subplots(2,2,figsize=(190/25.4,125/25.4))
    # Reserve a wider central gutter for the right-column y-axis labels.
    # Keep the full 190 mm publication width and increase height rather
    # than shrinking the text or changing the scientific data.
    fig.subplots_adjust(left=.125,right=.965,bottom=.115,top=.855,
                        wspace=.60,hspace=.55)
    y=np.array([r['year'] for r in rows])
    specs=[('plume_iou_pct',None,'3D plume IoU (%)'),
           ('pressure_rmse_bar','pressure_mae_bar','Pressure error (bar)'),
           ('saturation_rmse','saturation_mae','Active-grid saturation error'),
           ('plume_union_saturation_rmse','plume_union_saturation_mae','Plume-union saturation error')]
    handles=None
    for n,(ax,(k,k_mae,label)) in enumerate(zip(axs.flat,specs)):
        v=np.array([r[k] for r in rows])
        line,=ax.plot(y,v,'o-',color=BLUE,ms=3,mew=.7,mfc='white',label='RMSE' if k_mae else 'IoU')
        if k_mae:
            line2,=ax.plot(y,[r[k_mae] for r in rows],'s--',color=ORANGE,ms=3,mew=.7,mfc='white',label='MAE')
            handles=[line,line2]
        time_axis(ax)
        ax.set_ylabel(label,labelpad=3 if n%2==0 else 2)
        ax.tick_params(axis='both',pad=2.5)
        ax.set_xlim(0,4.1)  # Keep the final marker inside the frame.
        # Panel labels remain above the left edge; scientific scale factors
        # are anchored to the right edge, so neither can cover the other.
        ax.text(0.0,1.035,f'({chr(97+n)})',transform=ax.transAxes,
                ha='left',va='bottom',fontweight='bold',fontsize=9)
        if n<2: ax.set_xlabel('')
        if k=='plume_iou_pct':
            finite=v[np.isfinite(v)]
            if finite.size: ax.set_ylim(min(100,finite.min())-max(1,.08*(100-finite.min())),100.5)
        else:
            ax.set_ylim(bottom=0)
            fmt=ScalarFormatter(useMathText=True);fmt.set_powerlimits((-2,3));fmt.set_useOffset(False)
            ax.yaxis.set_major_formatter(fmt)
            ax.yaxis.set_offset_position('right')
            ax.yaxis.get_offset_text().set_fontsize(7.5)
    from matplotlib.lines import Line2D
    fig.legend(handles=handles+[Line2D([0],[0],color=GREY,ls='--',lw=.85,label='End of injection')],
               loc='upper center',bbox_to_anchor=(.54,.99),ncol=3,frameon=False,handlelength=2.5,columnspacing=2)
    save(fig,out,'fig_spe10_metrics',dpi=max(dpi,1000))


def mass_budget(path,summary_path,out):
    keys=['day','injected_co2_kg','stored_co2_kg','boundary_net_out_co2_kg','mass_residual_kg','mass_relative_error']
    if not path.is_file():
        warnings.warn(f'Mass budget missing: {path}. No mass statistics produced.')
        return None
    with path.open(newline='',encoding='utf-8-sig') as f:
        reader=csv.DictReader(f); require(set(keys)<=set(reader.fieldnames or []),'Mass budget missing required columns')
        rows=[{k:float(r[k]) for k in keys} for r in reader]
    require(bool(rows),'Empty mass CSV')
    rows.sort(key=lambda r:r['day'])
    require(all(np.isfinite(list(r.values())).all() for r in rows),'Nonfinite mass ledger')
    require(abs(rows[-1]['day']-1460)<1e-7,'Mass ledger does not reach day 1460')
    require(all(b['day']>a['day'] for a,b in zip(rows,rows[1:])), 'Duplicate mass record times')
    for r in rows:
        calc=r['injected_co2_kg']-r['stored_co2_kg']-r['boundary_net_out_co2_kg']
        # Different floating-point subtraction order can change tiny residuals.
        require(abs(calc-r['mass_residual_kg'])<=max(1e-5,1e-14*abs(r['injected_co2_kg'])),f"Mass ledger mismatch at day {r['day']}")
        rel=abs(r['mass_residual_kg'])/max(abs(r['injected_co2_kg']),1.)
        require(np.isclose(rel,r['mass_relative_error'],rtol=1e-8,atol=1e-18),'Relative mass residual mismatch')
    final=rows[-1]
    require(np.isclose(final['injected_co2_kg'],878000.0,rtol=1e-6,atol=1e-3),'Final injected mass is inconsistent with 439 t/yr for 2 yr')
    crosscheck=None
    if summary_path.is_file():
        raw=json.loads(summary_path.read_text())['mass_budget']
        b={k:float(raw[k]) for k in keys}
        require(np.isfinite(list(b.values())).all(),'Nonfinite final summary mass ledger')
        # The final CSV row and summary are separate GPU reductions of the same
        # state. Compare the small residual on the scale of the underlying
        # masses, not relative to the near-zero residual itself.
        scale=max(abs(final['injected_co2_kg']),abs(final['stored_co2_kg']),
                  abs(final['boundary_net_out_co2_kg']),1.)
        cross_atol=max(1e-5,1e-12*scale)
        for k in ('day','injected_co2_kg','boundary_net_out_co2_kg'):
            require(np.isclose(b[k],final[k],rtol=0,atol=max(1e-7,16*np.spacing(abs(final[k])))),
                    f'summary/CSV mismatch {k}: summary={b[k]:.17g}, CSV={final[k]:.17g}')
        calc=b['injected_co2_kg']-b['boundary_net_out_co2_kg']-b['stored_co2_kg']
        require(abs(calc-b['mass_residual_kg'])<=max(1e-5,1e-14*scale),
                f'Summary mass ledger inconsistent: calculated={calc:.17g}, recorded={b["mass_residual_kg"]:.17g}')
        rel=abs(b['mass_residual_kg'])/max(abs(b['injected_co2_kg']),1.)
        require(np.isclose(rel,b['mass_relative_error'],rtol=1e-8,atol=1e-18),
                'Summary relative mass residual mismatch')
        for k in ('stored_co2_kg','mass_residual_kg'):
            require(abs(b[k]-final[k])<=cross_atol,
                    f'summary/CSV mismatch {k}: summary={b[k]:.17g}, CSV={final[k]:.17g}, '
                    f'difference={b[k]-final[k]:.9g} kg, cross-check tolerance={cross_atol:.9g} kg')
        crosscheck={'summary_final_mass_budget':b,'csv_final_mass_budget':final,
                    'stored_mass_difference_kg':b['stored_co2_kg']-final['stored_co2_kg'],
                    'residual_difference_kg':b['mass_residual_kg']-final['mass_residual_kg'],
                    'crosscheck_absolute_tolerance_kg':cross_atol}
        print('Final mass ledger cross-check:',json.dumps(crosscheck,indent=2),flush=True)
    csv_write(out/'spe10_mass_budget.csv',rows)
    a={k:np.array([r[k] for r in rows]) for k in keys}
    endpoints=[r for r in rows if np.isclose(r['day'],730,rtol=0,atol=1e-7) or np.isclose(r['day'],1460,rtol=0,atol=1e-7)]
    return {'endpoint_mass_budgets':endpoints,'number_of_mass_records':len(rows),'record_interval_days':np.diff(a['day']).tolist(),'final_mass_budget':final,
            'max_absolute_recorded_residual_kg':float(np.max(np.abs(a['mass_residual_kg']))),
            'max_recorded_relative_mass_residual':float(np.max(a['mass_relative_error'])),
            'day_of_max_relative_residual':float(a['day'][np.argmax(a['mass_relative_error'])]),
            'final_summary_crosscheck':crosscheck}


def write_mass_numbers(out, report):
    if report is None:
        return
    f=report['final_mass_budget']
    lines=['MF-IMPES mass conservation (recorded values)',
           f"Number of mass records: {report['number_of_mass_records']}"]
    for r in report['endpoint_mass_budgets']:
        lines.extend([f"Day {r['day']:g} (year {r['day']/365:g}):",
                      f"  Injected: {r['injected_co2_kg']:.12g} kg ({r['injected_co2_kg']/1e3:.9g} t)",
                      f"  Stored: {r['stored_co2_kg']:.12g} kg ({r['stored_co2_kg']/1e3:.9g} t)",
                      f"  Net outward boundary mass: {r['boundary_net_out_co2_kg']:.12g} kg",
                      f"  Signed mass balance residual: {r['mass_residual_kg']:.9e} kg",
                      f"  Relative mass balance residual: {r['mass_relative_error']:.9e}"])
    lines.extend([f"Maximum recorded absolute residual: {report['max_absolute_recorded_residual_kg']:.9e} kg",
                  f"Maximum recorded relative residual: {report['max_recorded_relative_mass_residual']:.9e}",
                  f"Day of maximum relative residual: {report['day_of_max_relative_residual']:g}"])
    text='\n'.join(lines)+'\n'
    (out/'spe10_mass_numbers.txt').write_text(text,encoding='utf-8')
    print(text,flush=True)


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
            require(near(c['total_days'],1460) and near(c['injection_days'],730),'duration mismatch')
            require(near(c['pressure_dt'],1) and near(c['pressure_tol'],1e-7),'pressure settings mismatch')
            require(c.get('storage')=='compact' and c.get('pcg_mode')=='fused','not compact/fused')
            require(not c.get('profile',False),'kernel profiling enabled')
            require(near(s['mass_budget']['day'],1460),'final mass ledger not at day 1460')
            require(near(s['mass_budget']['injected_co2_kg'],878000),'unexpected total injection')
            if c.get('wells'):
                require(len(c['wells'])==1,'expected one injector')
                w=c['wells'][0]
                require(tuple(int(w[k]) for k in ('i','j','start_k','end_k'))==WELL and near(w['tons_per_year'],439),'unexpected well geometry/rate')
            require(int(s['pressure_steps'])==1460,'unexpected pressure-step count')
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
            require(near(s['days'],1460) and near(s['injection_days'],730) and near(s['report_days'],73),'duration/report mismatch')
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



def locate_run(results,solver,kind,override=None):
    if override is not None: return override.resolve()
    if not results.is_dir(): return results/f'{kind}_spe10_{solver}'
    candidates=[]
    for d in results.iterdir():
        n=d.name.lower()
        if not d.is_dir() or 'spe10' not in n or solver not in n: continue
        if re.search(r'(^|[_-])(cpu|smoke|test|debug|sens|sweep)([_-]|$)',n): continue
        is_mem=bool(re.search(r'memory|mem[_-]|profil',n))
        if (kind=='memory')!=is_mem: continue
        candidates.append(d)
    if len(candidates)>1:
        raise ValueError(f'Ambiguous SPE10 {kind} {solver} directories: {candidates}; specify --{solver}-'+('memory-dir' if kind=='memory' else 'dir'))
    return candidates[0] if candidates else results/f'{kind}_spe10_{solver}'


def load_active(root,case_override=None,mask_override=None):
    # Exact final case name preferred. Geological files use (x,y,z),
    # comparison archives use (time,z,y,x). Never assume all cells active.
    if case_override is not None: case=case_override.resolve()
    else:
        cases=sorted(set((root/'data').rglob('spe10_case_4yr_hyst.npz'))) if (root/'data').is_dir() else []
        if (root/'spe10_case_4yr_hyst.npz').is_file(): cases.append(root/'spe10_case_4yr_hyst.npz')
        require(len(cases)<=1,f'Multiple SPE10 case files: {cases}; use --case-npz')
        case=cases[0] if cases else None
    case_mask=None
    def read_mask(path):
        with np.load(path,allow_pickle=False) as z:
            require(tuple(int(scalar(z,k)) for k in ('nx','ny','nz'))==SHAPE[::-1],f'{path}: wrong dimensions')
            require(np.allclose([scalar(z,k) for k in ('dx','dy','dz')],SPACING,rtol=0,atol=1e-9),f'{path}: wrong spacing')
            if 'active_mask' not in z: return None
            a=np.asarray(z['active_mask']);require(a.shape==SHAPE[::-1],f'{path}: expected xyz mask, got {a.shape}')
            require(np.isin(a,[0,1]).all(),f'{path}: nonbinary active_mask')
            return np.transpose(a.astype(bool),(2,1,0)).copy()
    if case is not None:
        require(case.is_file(),f'Case file missing: {case}')
        case_mask=read_mask(case)
    if mask_override is not None:
        mask_path=mask_override.resolve();active=read_mask(mask_path)
        if case_mask is not None: require(np.array_equal(active,case_mask),'Explicit mask differs from final case mask')
    elif case_mask is not None: mask_path=case;active=case_mask
    else:
        candidates=sorted(set((root/'data').rglob('spe10_model2*.npz'))) if (root/'data').is_dir() else []
        candidates+=list(root.glob('spe10_model2*.npz'))
        require(len(candidates)==1,'No unique original SPE10 active_mask file; use --mask-npz path/to/spe10_model2.npz')
        mask_path=candidates[0];active=read_mask(mask_path)
        warnings.warn('Using active_mask from the source rock file; the simulation case has no embedded mask.')
    require(active is not None and active.any(),'Missing or empty active_mask')
    require(active[:,WELL[1],:].any(),'No active cells at the well-centered slice')
    return active,case,mask_path


def performance(td,jd,tm,jm,out,allow_unverified=False):
    audit=[]; perf={}
    for solver,short,t,m in [('taichi','mf',td,tm),('jutul','jutul',jd,jm)]:
        records={}
        for kind,d in [('timing',t),('memory',m)]:
            r=read_run(d,solver,SHAPE[::-1]);records[kind]=r
            if kind=='memory' and r['status']=='complete':r=external_profile(d,r);records[kind]=r
            if r['status']=='complete' and r['backend']!='gpu' and not allow_unverified:
                r.update(status='invalid',reason='GPU backend metadata absent from console.log')
            if kind=='timing' and r['status']=='complete' and r['timing_sampled']:
                r.update(status='invalid',reason='Memory sampling enabled in timing job')
            if kind=='memory' and d.resolve()==t.resolve():
                r.update(status='invalid',reason='Memory job must be separate from timing job')
            audit.append(dict(solver=solver,job_kind=kind,**r))
            if r['status']!='complete': print(f'WARNING: {solver} {kind}: {r["status"]}: {r["reason"]} ({d})',file=sys.stderr)
        t,m=records['timing'],records['memory']
        perf.update({f'{short}_time_s':t['timing_s'] if t['status']=='complete' else None,
                     f'{short}_gpu_mib':m['gpu_mib'] if m['status']=='complete' else None,
                     f'{short}_host_mib':m['host_lifetime_mib'] if m['status']=='complete' else None,
                     f'{short}_time_status':t['status'], f'{short}_memory_status':m['status']})
    for s in ('mf','jutul'):
        for k in ('gpu','host'):
            v=perf[f'{s}_{k}_mib'];perf[f'{s}_{k}_gib']=v/1024 if v is not None else None
    a,b=perf['mf_time_s'],perf['jutul_time_s'];perf['speedup']=b/a if a and b else None
    a,b=perf['mf_gpu_mib'],perf['jutul_gpu_mib'];perf['gpu_reduction_pct']=100*(1-a/b) if a and b else None
    perf['host_note']='Process high-water RSS: MF-IMPES after export; Jutul-FIM at simulation end.'
    perf['timing_note']='MF-IMPES: solver_wall_s; Jutul-FIM: simulation_call_seconds.'
    csv_write(out/'spe10_performance.csv',[perf]);csv_write(out/'spe10_performance_sources.csv',audit)
    print('Performance:',json.dumps(perf,indent=2),flush=True)
    return perf


def safe_json(value):
    # Valid JSON null for undefined IoU or empty plume union.
    if isinstance(value,dict): return {k:safe_json(v) for k,v in value.items()}
    if isinstance(value,list): return [safe_json(v) for v in value]
    if isinstance(value,float) and not math.isfinite(value): return None
    return value


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('.'));p.add_argument('--results',type=Path)
    for solver in ('taichi','jutul'):
        p.add_argument(f'--{solver}-dir',type=Path);p.add_argument(f'--{solver}-memory-dir',type=Path);p.add_argument(f'--{solver}-npz',type=Path)
    p.add_argument('--case-npz',type=Path);p.add_argument('--mask-npz',type=Path)
    p.add_argument('--outdir',type=Path);p.add_argument('--scratch',type=Path)
    p.add_argument('--dpi',type=int,default=600);p.add_argument('--metrics-only',action='store_true',help='Skip figures, extract metrics/mass/performance')
    p.add_argument('--allow-unverified-gpu',action='store_true',help='include runs with missing GPU backend metadata after checking the backend')
    p.add_argument('--performance-only',action='store_true');p.add_argument('--replot-metrics-only',action='store_true')
    args=p.parse_args();require(args.dpi>0,'DPI must be positive')
    root=args.root.resolve();results=(args.results or root/'results').resolve()
    out=(args.outdir or root/'analysis/spe10').resolve();out.mkdir(parents=True,exist_ok=True);figs=out/'figures';figs.mkdir(exist_ok=True)
    if args.replot_metrics_only:
        with (out/'spe10_comparison_metrics.csv').open(newline='') as f:
            rows=[{k:float(v) for k,v in r.items()} for r in csv.DictReader(f)]
        require(np.allclose([r['day'] for r in rows],DAYS,rtol=0,atol=1e-7),'Unexpected time schedule in metrics CSV')
        metrics_figure(rows,figs,args.dpi);return
    td=locate_run(results,'taichi','timing',args.taichi_dir);jd=locate_run(results,'jutul','timing',args.jutul_dir)
    tm=locate_run(results,'taichi','memory',args.taichi_memory_dir);jm=locate_run(results,'jutul','memory',args.jutul_memory_dir)
    tf=(args.taichi_npz or td/'taichi_comparison_data_3d.npz').resolve();jf=(args.jutul_npz or jd/'jutul_comparison_data_3d_fullgpu.npz').resolve()
    print('Timing directories:',td,jd,'\nMemory directories:',tm,jm,flush=True)
    perf=performance(td,jd,tm,jm,out,args.allow_unverified_gpu)
    if args.performance_only: return
    for f in (tf,jf):require(f.is_file(),f'Missing comparison archive: {f}; use --taichi-dir/--jutul-dir or explicit --taichi-npz/--jutul-npz')
    active,case,mask_path=load_active(root,args.case_npz,args.mask_npz)
    print('MF-IMPES:',tf,'\nJutul-FIM:',jf,'\nActive mask:',mask_path, f'({active.sum()} / {active.size} cells)',flush=True)
    if args.scratch:args.scratch.mkdir(parents=True,exist_ok=True)
    report={'taichi_npz':str(tf),'jutul_npz':str(jf),'case_npz':str(case) if case else None,'mask_npz':str(mask_path),'mask_order_on_disk':'xyz','mask_order_for_fields':'zyx','active_cells':int(active.sum()),'total_cells':int(active.size),'spacing_xyz_m':SPACING.tolist(),'well_zero_based':list(WELL),'threshold':THRESHOLD,'performance':perf}
    def write_report(): (out/'spe10_summary.json').write_text(json.dumps(safe_json(report),indent=2,allow_nan=False))
    with tempfile.TemporaryDirectory(prefix='spe10_fields_',dir=args.scratch) as scratch:
        require(shutil.disk_usage(scratch).free>900_000_000,'Need at least 0.9 GB scratch for four memory-mapped fields; use --scratch')
        t=Archive(tf,scratch,'T');j=Archive(jf,scratch,'J');t.active=j.active=active
        for a in (t,j):
            require(np.allclose(a.spacing,SPACING,rtol=0,atol=1e-9),'Wrong SPE10 spacing')
            require(a.inj==730 and a.total==1460,'Wrong injection/total time')
            require(a.j==WELL[1],'Expected zero-based well y-index 40')
        rows=calculate_metrics(t,j,active);endpoints=[r for r in rows if r['day'] in (730.,1460.)]
        report.update(initial_pressure_rmse_bar=rmse((t.p0-j.p0)[active]),endpoint_metrics=endpoints,report_days=t.days.tolist())
        extrema={}
        for key in ('plume_iou_pct','pressure_rmse_bar','pressure_mae_bar','saturation_rmse','saturation_mae','plume_union_saturation_rmse','plume_union_saturation_mae'):
            valid=[r for r in rows if math.isfinite(r[key])]
            if valid:
                lo=min(valid,key=lambda r:r[key]);hi=max(valid,key=lambda r:r[key])
                extrema[key]={'min':lo[key],'min_day':lo['day'],'max':hi[key],'max_day':hi['day']}
        report['temporal_extrema']=extrema
        csv_write(out/'spe10_comparison_metrics.csv',rows);csv_write(out/'spe10_endpoint_metrics.csv',endpoints)
        print('Endpoint metrics:',json.dumps(safe_json(endpoints),indent=2),flush=True)
        write_report()
        # Read the CO2 mass ledger from the MF-IMPES timing run.
        report['mass_budget']=mass_budget(td/'co2_mass_budget.csv',td/'summary.json',out)
        write_mass_numbers(out,report['mass_budget']);write_report()
        if not args.metrics_only:
            report.update(spatial_figure(t,j,figs,args.dpi,active));write_report()
            metrics_figure(rows,figs,args.dpi)
    print('Finished:',out,flush=True)

if __name__=='__main__': main()
