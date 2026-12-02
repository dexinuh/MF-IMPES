#!/usr/bin/env python3
"""Orthographic 3-D cutaway of the original reservoir arrays (x,y,z).
Three orthogonal cuts meet at the well, just below its completion interval.
Outer surfaces show boundary cell values; internal surfaces show actual slices.
No interpolation, averaging, or synthetic geological data. Geometry is scaled
independently for readability, especially the thin SPE10 model.
"""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, LogNorm
from matplotlib.transforms import Affine2D
from matplotlib.patches import Polygon, Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import LogFormatterMathtext
import matplotlib.patheffects as pe

MM=1/25.4
DPI=600
INACTIVE='#dedede'
# Orthographic camera and screen-coordinate basis.
# Camera looks from (+x,-y,-depth); screen right points toward (+x,+y,0).
AZ=np.deg2rad(-55); EL=np.deg2rad(27)
RIGHT=np.array([-np.sin(AZ),np.cos(AZ),0.])
UP=np.array([-np.sin(EL)*np.cos(AZ),-np.sin(EL)*np.sin(AZ),-np.cos(EL)])
PROJ=np.vstack([RIGHT,UP])

def load(path,well,display):
    with np.load(path,allow_pickle=False) as d:
        shape=tuple(int(d[k]) for k in ('nx','ny','nz'))
        spacing=np.array([float(d[k]) for k in ('dx','dy','dz')])
        fields={k: d[k] for k in ('poro','kx','ky','kz')}
        assert all(a.shape==shape for a in fields.values())
        assert np.array_equal(fields['kx'],fields['ky']), 'Kx differs from Ky; add a separate panel.'
        active=d['active_mask'].astype(bool) if 'active_mask' in d else np.ones(shape,bool)
        assert active.shape==shape
        ix,iy,k0,k1=well; iz=min(k1+1,shape[2]-1)
        print(path,shape,spacing,'cut cells', (ix,iy,iz), 'cut coordinates (m)',(np.array([ix,iy,iz])+.5)*spacing)
        return dict(shape=np.array(shape),spacing=spacing,fields=fields,active=active,well=well,cut=(ix,iy,iz),display=np.array(display))

def project(s,p):
    return np.asarray(p) / s['shape'] * s['display'] @ PROJ.T

def faces(s,field):
    """Return visible rectangular pieces: fixed axis, cell index, plotted plane,
    two varying axes, their clip limits. Coordinates are in cell-edge units.
    The removed corner is x>=cutx, y<=cuty, depth<=cutz.
    """
    nx,ny,nz=s['shape']; ix,iy,iz=s['cut']; x,y,z=np.array(s['cut'])+.5
    # top z=0: left strip and back strip; y=0: left strip and lower strip;
    # x=nx: back strip and lower strip. No hidden exterior faces are shown.
    pieces=[(2,0,0,0,1,0,x,0,ny),(2,0,0,0,1,x,nx,y,ny),
            (1,0,0,0,2,0,x,0,nz),(1,0,0,0,2,x,nx,z,nz),
            (0,nx-1,nx,1,2,y,ny,0,nz),(0,nx-1,nx,1,2,0,y,z,nz),
            (0,ix,x,1,2,0,y,0,z),(1,iy,y,0,2,x,nx,0,z),(2,iz,z,0,1,x,nx,0,y)]
    a=s['fields'][field]; mask=~s['active']
    for axis,idx,fixed,u,v,u0,u1,v0,v1 in pieces:
        vals=np.take(a,idx,axis=axis); bad=np.take(mask,idx,axis=axis)
        # Remaining dimensions are ascending; u < v for every piece.
        vals=np.ma.array(vals.T,mask=bad.T | ~np.isfinite(vals.T) | ((vals.T<=0) if field!='poro' else False))
        yield vals,(axis,fixed,u,v,u0,u1,v0,v1)

def paint(ax,s,field,cmap,norm):
    for vals,(axis,fixed,u,v,u0,u1,v0,v1) in faces(s,field):
        base=np.zeros(3); base[axis]=fixed
        du=np.zeros(3); du[u]=1
        dv=np.zeros(3); dv[v]=1
        O=project(s,base); U=project(s,base+du)-O; V=project(s,base+dv)-O
        trans=Affine2D.from_values(U[0],U[1],V[0],V[1],O[0],O[1])+ax.transData
        poly=np.array([O+U*a+V*b for a,b in [(u0,v0),(u1,v0),(u1,v1),(u0,v1)]])
        patch=Polygon(poly,closed=True,facecolor='none',edgecolor='none',transform=ax.transData)
        ax.add_patch(patch)
        im=ax.imshow(vals,origin='lower',extent=(0,s['shape'][u],0,s['shape'][v]),cmap=cmap,norm=norm,interpolation='nearest',transform=trans,aspect='equal',zorder=2)
        im.set_clip_path(patch)
    # Draw physical silhouette and edges of the cut, not artificial rectangle seams.
    nx,ny,nz=s['shape']; x,y,z=np.array(s['cut'])+.5
    edges=[[(0,0,0),(0,ny,0),(nx,ny,0),(nx,ny,nz),(nx,0,nz),(0,0,nz),(0,0,0)],
           [(0,0,0),(x,0,0),(x,y,0),(nx,y,0),(nx,ny,0)],
           [(x,0,0),(x,0,z),(nx,0,z),(nx,0,nz)],
           [(nx,y,0),(nx,y,z),(nx,0,z)],
           [(x,y,0),(x,y,z),(x,0,z)],[(x,y,z),(nx,y,z)],
           [(0,0,0),(0,0,nz)]]
    for line in edges:
        p=project(s,line); ax.plot(p[:,0],p[:,1],color='#454545',lw=.45,zorder=4,solid_joinstyle='round')
    # Completion interval, exactly at the intersection of the two well-centred cuts.
    ix,iy,k0,k1=s['well']; w=project(s,[(ix+.5,iy+.5,k0),(ix+.5,iy+.5,k1+1)])
    ax.plot(w[:,0],w[:,1],color='white',lw=1.6,zorder=5,solid_capstyle='butt',path_effects=[pe.Stroke(linewidth=2.8,foreground='black'),pe.Normal()])
    # Axis directions and physical extent annotations on the outer edges.
    corners=project(s,[[i,j,k] for i in (0,nx) for j in (0,ny) for k in (0,nz)])
    xmin,ymin=corners.min(0); xmax,ymax=corners.max(0)
    # Label outside bottom edges and left vertical edge, using physical extent.
    def label(p,text,offset,rotation=0):
        q=project(s,p)+np.asarray(offset); ax.text(*q,text,fontsize=7.2,ha='center',va='center',rotation=rotation,zorder=6)
    unit='km' if max(s['shape']*s['spacing'])>1000 else 'm'; scale=1000 if unit=='km' else 1
    L=s['shape']*s['spacing']/scale
    fmt=lambda n: f'{n:.4g}'
    label((nx/2,0,nz),f'$x$: {fmt(L[0])} {unit}',(0,-.10),0)
    label((nx,ny/2,nz),f'$y$: {fmt(L[1])} {unit}',(.11,-.12),0)
    label((0,0,nz/2),f'$z$: {fmt(L[2])} {unit}',(-.10,0),90)
    ax.set_xlim(xmin-.23,xmax+.29); ax.set_ylim(ymin-.23,ymax+.08); ax.set_aspect('equal'); ax.axis('off')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kimberlina',type=Path,default=Path('reservoir_data_3d(2).npz'))
    p.add_argument('--spe10',type=Path,default=Path('spe10_model2(1).npz'))
    p.add_argument('--outdir',type=Path,default=Path('.')); args=p.parse_args(); args.outdir.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,'svg.fonttype':'none','mathtext.fontset':'stixsans','savefig.facecolor':'white'})
    ss=[load(args.kimberlina,(100,50,70,72),(1.,1.,1.12)),load(args.spe10,(27,40,43,54),(.82,1.2,.64))]
    fields=['poro','kx','kz']; titles=[r'Porosity, $\phi$',r'Horizontal permeability, $K_x=K_y$',r'Vertical permeability, $K_z$']
    lo=np.inf; hi=0; pm=.5
    for s in ss:
        for f in fields:
            for a,_ in faces(s,f):
                if a.count():
                    if f=='poro': pm=max(pm,float(a.max()))
                    else: lo=min(lo,float(a.min())); hi=max(hi,float(a.max()))
    e0=int(np.floor(np.log10(lo))); e1=int(np.ceil(np.log10(hi)))
    print('Shared permeability limits:',10.**e0,10.**e1)
    norms=[Normalize(0,pm),LogNorm(10.**e0,10.**e1)]
    maps=[plt.colormaps['viridis'].copy(),plt.colormaps['cividis'].copy()]
    for cmap in maps: cmap.set_bad(INACTIVE)
    fig=plt.figure(figsize=(190*MM,145*MM))
    left=.018; w=.314; gap=.011
    for j,t in enumerate(titles): fig.text(left+j*(w+gap)+w/2,.961,t,ha='center',fontsize=8.6)
    for r,(s,name) in enumerate(zip(ss,['Kimberlina','SPE10 Model 2'])):
        bottom=[.535,.17][r]; height=[.365,.31][r]
        for j,f in enumerate(fields):
            ax=fig.add_axes([left+j*(w+gap),bottom,w,height]); paint(ax,s,f,maps[0 if j==0 else 1],norms[0 if j==0 else 1]);
            fig.text(left+j*(w+gap)+.013,[.925,.505][r],f'({chr(97+r*3+j)})'+('  '+name if j==0 else ''),ha='left',va='top',fontsize=8.4,fontweight='bold')
    for j,(cmap,norm,label) in enumerate(zip(maps,norms,[r'Porosity, $\phi$','Permeability (mD)'])):
        x=.09 if j==0 else .40; width=.22 if j==0 else .53
        cax=fig.add_axes([x,.105,width,.018]); sm=plt.cm.ScalarMappable(norm=norm,cmap=cmap)
        ticks=np.linspace(0,pm,6) if j==0 else 10.**np.unique(np.r_[np.arange(e0,e1+1,2),e1])
        cb=fig.colorbar(sm,cax=cax,orientation='horizontal',ticks=ticks,format=None if j==0 else LogFormatterMathtext()); cb.set_label(label,labelpad=2); cb.ax.tick_params(labelsize=7.5,pad=2,length=2); cb.ax.minorticks_off(); cb.outline.set_linewidth(.5)
    handles=[Line2D([0],[0],color='white',lw=1.6,path_effects=[pe.Stroke(linewidth=2.8,foreground='black'),pe.Normal()],label='Injection interval'),Patch(facecolor=INACTIVE,edgecolor='.4',lw=.5,label='Inactive SPE10 cell')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.004),ncol=2,frameon=False,fontsize=8)
    for ext in ('png','pdf','tiff'):
        path=args.outdir/f'fig_geological_models_3d.{ext}'
        fig.savefig(path,dpi=DPI,**({'pil_kwargs':{'compression':'tiff_lzw'}} if ext=='tiff' else {})); print('Saved',path)
    plt.close(fig)
if __name__=='__main__':main()
