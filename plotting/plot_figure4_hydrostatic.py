#!/usr/bin/env python3
"""Plot the paired 10/20-year Kimberlina fields from the original NPZ schema.
Requires NumPy and Matplotlib. No smoothing or resampling is performed.
"""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable


def read(path):
    with np.load(path, allow_pickle=False) as f:
        t = f['times_days'].ravel()
        idx = []
        for day in (3650., 7300.):
            a = np.flatnonzero(np.isclose(t, day, atol=1e-7, rtol=0))
            if len(a) != 1:
                raise ValueError(f'{path}: expected one output at day {day}, got {a}')
            idx.append(int(a[0]))
        p0 = f['p0_bar']
        p = f['pressure_bar'][idx]
        s = f['saturation'][idx]
        nz, ny, nx = p0.shape
        dx, dy, dz = (float(f[k].ravel()[0]) for k in ('dx', 'dy', 'dz'))
        iy = int(f['slice_y_index'].ravel()[0])
    if p.shape != (2,nz,ny,nx) or s.shape != p.shape or not 0 <= iy < ny:
        raise ValueError(f'{path}: inconsistent dimensions')
    if not all(np.isfinite(a).all() for a in (p0,p,s)):
        raise ValueError(f'{path}: nonfinite fields')
    return dict(p0=p0,p=p,s=s,dp=p-p0[None],grid=(nx,ny,nz,dx,dy,dz,iy))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--taichi', required=True)
    ap.add_argument('--jutul', required=True)
    ap.add_argument('--out', default='fig4_kimberlina_hydrostatic.pdf')
    ap.add_argument('--pressure-limit', type=float, default=None,
                    help='Symmetric pressure change colour limit, e.g. 1.2 bar to match the old figure. Default: maximum absolute value on all four slices.')
    ap.add_argument('--threshold', type=float, default=0.01)
    a = ap.parse_args()
    T, J = read(a.taichi), read(a.jutul)
    if not np.allclose(T['grid'],J['grid'],rtol=0,atol=1e-9):
        raise ValueError('Grid/slice mismatch')
    if not np.allclose(T['p0'], J['p0'], rtol=0,atol=1e-8):
        raise ValueError('Initial pressures do not match; do not compare these outputs')
    nx,ny,nz,dx,dy,dz,iy=T['grid']; iy=int(iy)
    if (nx,ny,nz)!=(200,100,100):
        raise ValueError('Expected the 2M Kimberlina base grid (200,100,100)')
    z=(np.arange(nz)+0.5)*dz
    expected=100-np.log1p(-4.4e-5*1000*9.80665e-5*z)/4.4e-5
    if not np.allclose(T['p0'], expected[:,None,None], rtol=0,atol=1e-7):
        raise ValueError('Initial pressure is not the requested compressible hydrostatic profile')
    x=(np.arange(nx)+0.5)*dx/1000
    y=(np.arange(ny)+0.5)*dy/1000
    z=z/1000
    v=max(float(np.max(np.abs(d['dp'][:,:,iy,:]))) for d in (T,J))
    limit=a.pressure_limit if a.pressure_limit is not None else max(v,1e-12)
    if limit <= 0: raise ValueError('pressure-limit must be positive')
    print(f'Max initial-pressure difference: {np.max(np.abs(T["p0"]-J["p0"])):.9g} bar')
    print(f'Actual maximum absolute slice pressure change: {v:.9g} bar; colour limit: {limit:.9g} bar')
    for n,year in enumerate((10,20)):
        m1=T['s'][n]>a.threshold; m2=J['s'][n]>a.threshold
        union=m1|m2
        dp=T['p'][n]-J['p'][n]; ds=T['s'][n]-J['s'][n]
        print(f'Year {year}: IoU={100*np.count_nonzero(m1&m2)/max(np.count_nonzero(union),1):.6f}%; pressure RMSE={np.sqrt(np.mean(dp**2)):.9g} bar; full-grid S RMSE={np.sqrt(np.mean(ds**2)):.9g}; plume-union S RMSE={np.sqrt(np.mean(ds[union]**2)) if union.any() else float("nan"):.9g}')
        for name,d in [('MF-IMPES',T),('Jutul-FIM',J)]:
            print(f'  {name}: pressure change min/max {d["dp"][n].min():.9g}/{d["dp"][n].max():.9g} bar; saturation min/max {d["s"][n].min():.9g}/{d["s"][n].max():.9g}')
    # Shared plume window based on the union of all four masks.
    mask=np.any(T['s']>a.threshold,axis=0)|np.any(J['s']>a.threshold,axis=0)
    coords=np.where(mask)
    if len(coords[0]):
        def lim(vals,inds,spacing,extent):
            return max(0,float(vals[inds.min()]-2*spacing)), min(extent,float(vals[inds.max()]+2*spacing))
        xl=lim(x,coords[2],dx/1000,nx*dx/1000)
        yl=lim(y,coords[1],dy/1000,ny*dy/1000)
        zl=lim(z,coords[0],dz/1000,nz*dz/1000)
    else:
        xl=(0,nx*dx/1000); yl=(0,ny*dy/1000); zl=(0,nz*dz/1000)
    fig=plt.figure(figsize=(14,6.6))
    gs=fig.add_gridspec(3,4,height_ratios=[1,1,0.075],wspace=.42,hspace=.37,
                        left=.075,right=.975,top=.89,bottom=.11)
    snorm=Normalize(0,1); pnorm=Normalize(-limit,limit)
    for r,(name,d) in enumerate([('MF-IMPES',T),('Jutul-FIM',J)]):
        for n,year in enumerate((10,20)):
            ax=fig.add_subplot(gs[r,n],projection='3d')
            iz,jy,ix=np.where(d['s'][n]>a.threshold)
            ax.scatter(x[ix],y[jy],z[iz],c=d['s'][n,iz,jy,ix],cmap='viridis',norm=snorm,s=5,linewidths=0,depthshade=False,rasterized=True)
            ax.set(xlim=xl,ylim=yl,zlim=zl[::-1],xlabel='x (km)',ylabel='y (km)',zlabel='Depth (km)')
            ax.set_box_aspect([max(xl[1]-xl[0],.1),max(yl[1]-yl[0],.1),max(zl[1]-zl[0],.1)])
            ax.view_init(elev=25,azim=-60)
            ax.set_title(f'({chr(97+r*4+n)})  Year {year}',loc='left',fontsize=10)
            ax.tick_params(labelsize=7, pad=1)
            ax.zaxis.labelpad=1
            ax.xaxis.labelpad=2
            ax.yaxis.labelpad=2
            ax=fig.add_subplot(gs[r,n+2])
            ax.imshow(d['dp'][n,:,iy,:],extent=(0,nx*dx/1000,nz*dz/1000,0),origin='upper',cmap='RdBu_r',norm=pnorm,aspect='auto',interpolation='nearest')
            ax.set(xlabel='x (km)',ylabel='Depth (km)')
            ax.set_title(f'({chr(99+r*4+n)})  Year {year}',loc='left',fontsize=10)
            ax.tick_params(labelsize=8)
        fig.text(.018,.72 if r==0 else .34,name,rotation=90,va='center',fontsize=11,fontweight='bold')
    fig.text(.29,.955,'CO$_2$ saturation (3D)',ha='center',fontweight='bold')
    fig.text(.75,.955,'Pressure change (x–z)',ha='center',fontweight='bold')
    fig.colorbar(ScalarMappable(norm=snorm,cmap='viridis'),cax=fig.add_subplot(gs[2,:2]),orientation='horizontal',label='CO$_2$ saturation')
    fig.colorbar(ScalarMappable(norm=pnorm,cmap='RdBu_r'),cax=fig.add_subplot(gs[2,2:]),orientation='horizontal',label='Pressure change (bar)',extend='both' if limit<v else 'neither')
    out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(out,dpi=300,bbox_inches='tight'); plt.close(fig)
    print(f'Saved {out}')

if __name__=='__main__': main()
