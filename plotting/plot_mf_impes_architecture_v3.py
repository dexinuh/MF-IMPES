#!/usr/bin/env python3
"""MF-IMPES implementation schematic. All block IDs are illustrative.
Run: python plot_mf_impes_architecture_v3.py --outdir figures
Requires matplotlib. Exports editable SVG, vector PDF and 600 dpi PNG.
"""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, FancyArrowPatch, Circle
from matplotlib.lines import Line2D

WIDTH, HEIGHT = 180, 125  # mm
INK='#222222'; GRAY='#777777'; RULE='#A9A9A9'; PALE='#F3F3F3'
BLUE='#376884'; BLUE_PALE='#E7EFF3'; OCHRE='#AC6B32'; HALO='#F3E5D3'; HIST='#D7DDE0'
WHITE='#FFFFFF'
plt.rcParams.update({'font.family':'Liberation Sans','font.size':8,'mathtext.fontset':'stix',
                     'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})

def txt(ax,x,y,s,**kw):
    opts=dict(ha='center',va='center',fontsize=8,color=INK);opts.update(kw)
    ax.text(x,y,s,**opts)

def line(ax,pts,color=INK,lw=.65,ls='-'):
    ax.add_line(Line2D(*zip(*pts),color=color,lw=lw,ls=ls,solid_capstyle='butt'))

def arrow(ax,a,b,color=INK,lw=.65):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=7,color=color,lw=lw,shrinkA=0,shrinkB=0))

def rect(ax,x,y,w,h,fc=WHITE,ec=RULE,lw=.55):
    ax.add_patch(Rectangle((x,y),w,h,facecolor=fc,edgecolor=ec,lw=lw))

def panel(ax,y,letter,name):
    txt(ax,2,y,f'({letter})',ha='left',weight='bold',fontsize=9)
    txt(ax,10,y,name,ha='left',fontsize=9,weight='medium')

def cube(ax,x,y,n,s,edge=BLUE,fill=BLUE_PALE):
    def p(i,j,k): return x+s*(i+.53*j),y+s*(k+.34*j)
    for vertices,fc in [([p(0,0,0),p(n,0,0),p(n,0,n),p(0,0,n)],fill),
                        ([p(n,0,0),p(n,n,0),p(n,n,n),p(n,0,n)],fill),
                        ([p(0,0,n),p(n,0,n),p(n,n,n),p(0,n,n)],WHITE)]:
        ax.add_patch(Polygon(vertices,closed=True,facecolor=fc,edgecolor=edge,lw=.65))
    for i in range(1,n):
        for a,b in [(p(i,0,0),p(i,0,n)),(p(0,0,i),p(n,0,i)),(p(n,i,0),p(n,i,n)),(p(n,0,i),p(n,n,i)),(p(i,0,n),p(i,n,n)),(p(0,i,n),p(n,i,n))]:
            line(ax,[a,b],edge,.30)

def workflow(ax):
    panel(ax,122,'a','Time integration')
    # Two solver stages separated by the mass-preserving density update.
    y=108
    txt(ax,10,y,r'$p^n,\ S^n,\ S_{\max}^n$',fontsize=8.3)
    arrow(ax,(24,y),(29,y))
    rect(ax,29,102.8,36,11,WHITE,BLUE,.8)
    txt(ax,47,110,'Implicit pressure',color=BLUE,weight='medium')
    txt(ax,47,105.5,r'Face coefficients; PCG',fontsize=7)
    arrow(ax,(65,y),(70,y))
    txt(ax,81,110,r'$p^{n+1}$',fontsize=8.5)
    txt(ax,81,105.5,'Rescale to $S^0$',fontsize=7.3)
    arrow(ax,(91,y),(96,y))
    # One framed transport stage, with internal steps rather than a chain of cards.
    rect(ax,96,98.5,64,19,WHITE,OCHRE,.8)
    txt(ax,128,114,'Explicit transport substep',color=OCHRE,weight='medium')
    for xx,lab in [(106,'Activate\nblocks'),(128,'Fluxes\n& CFL'),(150,'Limit fluxes;\nupdate states')]:
        txt(ax,xx,106,lab,fontsize=7.3,linespacing=1.1)
    arrow(ax,(115,106),(119,106));arrow(ax,(137,106),(140,106))
    # Return branch to transport entrance, not pressure. Outer step indicated separately.
    line(ax,[(153,98.5),(153,96),(104,96)],OCHRE,.65)
    arrow(ax,(104,96),(104,98.5),OCHRE)
    txt(ax,128.5,92.4,r'$\sum_m\delta t_m<\Delta t_p$: repeat',fontsize=7.5,color=OCHRE)
    arrow(ax,(160,y),(164,y))
    txt(ax,172,110,r'$p^{n+1}$',fontsize=8.2)
    txt(ax,172,105.5,r'$S^{n+1},S_{\max}^{n+1}$',fontsize=7.4)
    txt(ax,2,93,r'$\sum_m\delta t_m=\Delta t_p$: advance to the next pressure step',ha='left',fontsize=7.5)
    line(ax,[(2,88.6),(178,88.6)],RULE,.45)

def pressure(ax):
    panel(ax,85,'b','Matrix-free pressure computation')
    txt(ax,19,79,'Full-grid fields',color=BLUE,weight='medium')
    cube(ax,6,56,5,3.12)
    txt(ax,19,52,r'$p,\ \phi,\ K,\ T,\ G$, PCG vectors',fontsize=7)
    arrow(ax,(34,66),(40,66),BLUE)
    cx,cy=57,66
    nodes=[(-12,0,'$-x$'),(12,0,'$+x$'),(0,11,'$-z$'),(0,-11,'$+z$'),(-7,-6,'$-y$'),(7,6,'$+y$')]
    for dx,dy,lab in nodes: line(ax,[(cx,cy),(cx+dx,cy+dy)],BLUE,.65)
    for dx,dy,lab in nodes:
        ax.add_patch(Circle((cx+dx,cy+dy),1.5,fc=WHITE,ec=BLUE,lw=.7))
        if dx==0: txt(ax,cx+3.8,cy+dy,lab,fontsize=7)
        elif dy==0: txt(ax,cx+dx,cy+dy+3,lab,fontsize=7)
        else: txt(ax,cx+dx+(3.2 if dx>0 else -3.2),cy+dy,lab,fontsize=7)
    ax.add_patch(Circle((cx,cy),2,fc=BLUE,ec=BLUE,lw=.7));txt(ax,cx,cy,'$i$',color=WHITE,fontsize=8)
    txt(ax,57,52,'Seven-point stencil',fontsize=7)
    arrow(ax,(73,66),(79,66),BLUE)
    # One row per fused kernel; labels emphasize implementation rather
    # than repeating the standard PCG algebra.
    txt(ax,111,80,'Fused PCG kernels',color=BLUE,weight='medium')
    x0,x1=81,141
    line(ax,[(x0,76.7),(x1,76.7)],BLUE,.8)
    for yy, label in [(72.5,'Stencil evaluation + reduction'),
                      (65.4,'Pressure/residual update + reduction'),
                      (58.3,'Jacobi preconditioning + reduction')]:
        txt(ax,111,yy,label,fontsize=7.5)
    for yy in [69.0,61.9]:
        line(ax,[(x0,yy),(x1,yy)],RULE,.4)
    line(ax,[(x0,54),(x1,54)],BLUE,.8)
    txt(ax,111,51.5,'Search-direction update between iterations',fontsize=6.8)
    # The same allocation is overwritten at distinct PCG stages;
    # no arrow implying a mathematical transform from Ad to z.
    txt(ax,161,80,'Shared work array',color=BLUE,weight='medium')
    rect(ax,148,65,26,7,BLUE_PALE,BLUE,.7)
    txt(ax,161,68.5,r'$N$ FP64 values',fontsize=7.5)
    txt(ax,161,75.5,'One allocation',fontsize=7.2)
    txt(ax,161,61.5,r'$A\mathbf{d}$ or $\mathbf{z}$',fontsize=8.2)
    txt(ax,161,57.6,'Successive PCG stages',fontsize=6.7)
    txt(ax,161,52,r'$8N$ bytes saved',fontsize=7.4)
    line(ax,[(2,47.5),(178,47.5)],RULE,.45)

def transport(ax):
    panel(ax,43.7,'c','Dynamically activated transport storage')
    # Example 2-D slice: slot IDs are arbitrary but map exactly to array segments.
    slots={(1,1):0,(2,1):1,(1,2):2,(0,2):3,(2,3):4,(2,2):5}
    def color(v): return OCHRE if v in (0,2) else HIST if v==4 else HALO if v>=0 else WHITE
    txt(ax,17,37.5,'Spatial blocks',weight='medium')
    s=5.65;x0=5.7;y0=12.7
    for j in range(4):
        for i in range(4): rect(ax,x0+i*s,y0+j*s,s,s,color(slots.get((i,j),-1)),RULE,.45)
    # zoom from one highlighted block, dashed connector without implying a data transformation.
    rect(ax,x0+s,y0+s,s,s,'none',INK,.9)
    line(ax,[(x0+2*s,y0+s),(32,20),(34.8,20)],GRAY,.55,':')
    txt(ax,17,10.3,'Slice through 3-D grid',fontsize=7)
    txt(ax,44,37.5,'Block detail',weight='medium')
    cube(ax,34.8,17.2,8,1.42,OCHRE,HALO)
    txt(ax,44,12.5,r'$8\times8\times8$ cells',fontsize=7.5)
    arrow(ax,(56,24),(62,24))
    txt(ax,76,37.5,'Block map',weight='medium')
    x0=64.7
    for j in range(4):
        for i in range(4):
            v=slots.get((i,j),-1)
            rect(ax,x0+i*s,y0+j*s,s,s,color(v),RULE,.45)
            txt(ax,x0+(i+.5)*s,y0+(j+.5)*s,str(v) if v>=0 else '−1',fontsize=7.4,color=WHITE if v in (0,2) else GRAY if v<0 else INK)
    txt(ax,76,10.3,'Spatial index → slot',fontsize=7)
    arrow(ax,(89,24),(97,24))
    # Packed storage layout: four contiguous rows with segment boundaries.
    txt(ax,137,39,'Packed FP64 storage',weight='medium')
    px,py,sw,sh=106,15.4,8.6,4.75
    for r,label in enumerate([r'$S$',r'$S_{\mathrm{new}}$',r'$S_{\max}$',r'$\theta$']):
        y=py+(3-r)*sh
        txt(ax,103.5,y+sh/2,label,ha='right',fontsize=8)
        for c in range(8): rect(ax,px+c*sw,y,sw,sh,color(c) if c<6 else WHITE,RULE,.5)
    for c in range(8): txt(ax,px+(c+.5)*sw,13.4,str(c),fontsize=7)
    # bracket active / spare slots (no interpretation as actual capacities)
    for a,b,lab in [(px,px+6*sw,'Allocated slots'),(px+6*sw,px+8*sw,'Spare')]:
        line(ax,[(a,11.4),(a,10.5),(b,10.5),(b,11.4)],GRAY,.55)
        txt(ax,(a+b)/2,8.6,lab,fontsize=6.9)
    txt(ax,137,36.3,'512 values per slot per field',fontsize=7,color=GRAY)
    # Compact legend and growth annotation, explicitly an example.
    for x,fc,lab in [(3,OCHRE,'Contains gas'),(37,HALO,'Neighbor'),(66,HIST,'Previously allocated'),(113,WHITE,'Unmapped block')]:
        rect(ax,x,3.2,3,3,fc,RULE,.5);txt(ax,x+4.5,4.7,lab,ha='left',fontsize=6.8)
    txt(ax,176,4.7,r'Growth: $128\to256\to512\cdots$',ha='right',fontsize=7.1)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--outdir',type=Path,default=Path(__file__).resolve().parent);a=p.parse_args();a.outdir.mkdir(parents=True,exist_ok=True)
    fig=plt.figure(figsize=(WIDTH/25.4,HEIGHT/25.4),facecolor=WHITE)
    ax=fig.add_axes([0,0,1,1]);ax.set_xlim(0,WIDTH);ax.set_ylim(0,HEIGHT);ax.set_aspect('equal');ax.axis('off')
    workflow(ax);pressure(ax);transport(ax)
    for ext in ['pdf','svg','png']:
        out=a.outdir/f'fig1_architecture_v3.{ext}';fig.savefig(out,dpi=600,facecolor=WHITE);print(out)
    plt.close(fig)

if __name__=='__main__': main()
