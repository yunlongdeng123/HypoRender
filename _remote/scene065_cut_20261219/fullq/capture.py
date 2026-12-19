"""Recover verified ownership from the exact cut-in branch, without touching the observations."""
from pathlib import Path
import sys,json
import numpy as np
D=Path(__file__).resolve().parent
J=D.parent
sys.path.insert(0,str(J/'sensor'))
import probe_masks as pm
ctx=pm.s.init()
for i in (45,60,75,95):
    src=J/'work/diff115/L1'/('raw%03d'%i)
    obs=json.loads((src/'sensor.json').read_bytes())
    req={'raw':i,'actors':obs['actors']}
    dest=D/'masks'/src.name
    dest.mkdir(exist_ok=True,parents=True)
    for view,row in obs['views'].items():
        z=pm.layers(ctx,req,view)
        for name in ('depth','owner','rgb'):
            key='native_rgb' if name=='rgb' else name
            assert pm.s.digest(z[name])==row[key+'_sha256'],(i,view,name)
        np.savez(dest/(view+'.npz'),**z)
        print('bound',i,view,row['owner_px']['a17'],flush=True)

