#!/usr/bin/env python3
"""Create five fixed-extent Kimberlina discretizations by deterministic cell-center resampling.
The base-grid NPZ supplies the rock properties for each resolution.
"""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
TARGETS = [500_000,1_000_000,2_000_000,4_000_000,8_000_000]
LABELS = ['0p5M','1M','2M','4M','8M']
def scalar(d,k): return float(np.asarray(d[k]).reshape(-1)[0])
def resample_nn(arr, dims):
    # Use nearest source cell at target cell centers. No periodic wrapping.
    ix=[np.minimum(arr.shape[q]-1, np.floor(((np.arange(n)+.5)/n)*arr.shape[q]).astype(np.int64)) for q,n in enumerate(dims)]
    return np.ascontiguousarray(arr[np.ix_(*ix)])
def build_one(source, dest, n, label):
    with np.load(source, allow_pickle=False) as d:
        shape=tuple(int(scalar(d,k)) for k in ('nx','ny','nz'))
        lengths=np.asarray([scalar(d,k) for k in ('dx','dy','dz')])*shape
        arrays={k:np.asarray(d[k],dtype=np.float64) for k in ('poro','kx','ky','kz')}
        assert all(v.shape==shape and np.isfinite(v).all() for v in arrays.values())
        assert np.all(arrays['poro']>0) and np.all(arrays['poro']<=1)
        assert all(np.all(arrays[k]>=0) for k in ('kx','ky','kz'))
    scale=(n/np.prod(shape))**(1/3)
    dims=tuple(max(3,int(round(x*scale))) for x in shape)
    # Prefer n_z >= 4 so well completion geometry is meaningful
    if dims[2]<4: raise ValueError(f'target {label} has fewer than four vertical layers')
    fields={k:resample_nn(v,dims) for k,v in arrays.items()}
    fields.update({k:np.asarray(v,dtype=np.int64) for k,v in zip(('nx','ny','nz'),dims)})
    fields.update({k:np.asarray(v,dtype=np.float64) for k,v in zip(('dx','dy','dz'),lengths/np.asarray(dims))})
    dest.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(dest,**fields)
    return {'label':label,'grid':dims,'cells':int(np.prod(dims)),'spacing_m':(lengths/np.asarray(dims)).tolist(),
            'original_grid':shape, 'resampling':'cell-centered nearest-neighbor',
            'sha256':hashlib.sha256(dest.read_bytes()).hexdigest()}
def main():
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--out',default='data/grids')
    a=p.parse_args();src=Path(a.input).expanduser().resolve(); out=Path(a.out).resolve()
    if not src.exists(): raise FileNotFoundError(f'Original geological input NPZ missing: {src}')
    manifest=[]
    for label,n in zip(LABELS,TARGETS):
        info=build_one(src,out/f'kimberlina_{label}.npz',n,label); manifest.append(info)
        print(label, info['grid'], info['cells'], flush=True)
    (out/'grid_metadata.json').write_text(json.dumps(manifest,indent=2))
if __name__=='__main__':main()
