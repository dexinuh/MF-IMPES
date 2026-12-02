#!/usr/bin/env python3
"""Check input files and prepare benchmark grids."""
import argparse, hashlib, json, shutil
from pathlib import Path
import numpy as np
from build_grids import build_one, LABELS, TARGETS
ROOT = Path(__file__).resolve().parents[1]

def hydrostatic(nz, dz):
    z = (np.arange(nz, dtype=np.float64)+0.5)*dz
    arg = -4.4e-5*1000.0*9.80665e-5*z
    if np.any(arg <= -1): raise ValueError('Invalid compressible hydrostatic pressure')
    return 100.0-np.log1p(arg)/4.4e-5

def scalar(d, k): return np.asarray(d[k]).reshape(-1)[0].item()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input-dir',type=Path,default=ROOT/'data');p.add_argument('--out',type=Path,default=ROOT/'data/grids');p.add_argument('--verify-only',action='store_true');p.add_argument('--grid',choices=LABELS+['spe10'],action='append',help='Stage selected grids only; default all');a=p.parse_args()
    inp=a.input_dir.resolve(); out=a.out.resolve()
    for line in (ROOT/'data/SHA256SUMS.txt').read_text().splitlines():
        digest,name=line.split();f=inp/name
        if not f.is_file():raise FileNotFoundError(f'Missing original input: {f}. See data/README.md')
        if hashlib.sha256(f.read_bytes()).hexdigest()!=digest:raise ValueError(f'Input checksum mismatch: {f}')
    with np.load(inp/'spe10_case_4yr_hyst.npz',allow_pickle=False) as d:
        shape=tuple(int(scalar(d,k)) for k in ('nx','ny','nz'))
        if shape!=(60,220,85) or list(d['well_ijk0'])!=[27,40,43,54] or scalar(d,'injection_rate_tpy')!=439:raise ValueError('Unexpected SPE10 case metadata')
        if not np.array_equal(d['p0_bar_z'],hydrostatic(shape[2],scalar(d,'dz'))):raise ValueError('SPE10 initial pressure differs from analytic profile')
        if not d['active_mask'][27,40,43:55].all():raise ValueError('Inactive SPE10 completion cell')
    print('Input checksums and SPE10 metadata verified.')
    if a.verify_only:return
    out.mkdir(parents=True,exist_ok=True); meta=[]
    selected=a.grid or LABELS+['spe10']
    for label,n in zip(LABELS,TARGETS):
        if label not in selected:continue
        f=out/f'kimberlina_{label}.npz'
        info=build_one(inp/'reservoir_data_3d.npz',f,n,label)
        with np.load(f,allow_pickle=False) as d: fields={k:d[k] for k in d.files}
        nx,ny,nz=(int(scalar(fields,k)) for k in ('nx','ny','nz'))
        fields['p0_bar_z']=hydrostatic(nz,scalar(fields,'dz'))
        np.savez_compressed(f,**fields)
        info.update(sha256=hashlib.sha256(f.read_bytes()).hexdigest(),well_ijk0=[nx//2,ny//2,int(nz*.70),int(nz*.72)],initial_pressure='compressible_cell_centers')
        meta.append(info);print(label,info['grid'],info['cells'],flush=True)
    if 'spe10' in selected:shutil.copy2(inp/'spe10_case_4yr_hyst.npz',out/'spe10.npz')
    (out/'grid_metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
if __name__=='__main__':main()
