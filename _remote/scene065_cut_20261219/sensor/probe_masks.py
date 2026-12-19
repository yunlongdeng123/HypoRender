"""Capture per-ray features in a separate GPU worker. No changes to user observations."""
import json
from pathlib import Path
import sys
import numpy as np

import service as s


def layers(ctx, req, key):
    i=req['raw']
    name='CAM_'+key.upper()
    row=ctx.frames[i]
    offset=np.array(row['map_offset'])
    delta={a:s.anchor(s.matrix(ctx.refs[i][a],p),offset) for a,p in req['actors'].items()}
    shift=delta.get('ego',np.eye(4))
    motions={ctx.tags[a]:T for a,T in delta.items() if a!='ego' and not np.array_equal(T,np.eye(4))}
    rt=ctx.rt
    cam=ctx.rig._physical(i,name)[0]
    exp=s.Exposure(rt,cam)
    with s.gpu._LOCK,rt.torch.no_grad():
        out=exp._query(shift,motions,set(),(0,))
        without={tag:T for tag,T in motions.items() if tag!=ctx.tags['a17']}
        orig=exp._query(shift,without,set(),None) if ctx.tags['a17'] in motions else out
    return dict(owner=out['owner'],depth=out['depth'],dynamic=out['alpha']-out['parts'][0]['visible'],
                a17_prior=(orig['owner']==ctx.tags['a17']),rgb=out['rgb'])


def capture(ctx,req,folder):
    i=req['raw']
    receipt=json.loads((Path(req['out'])/'sensor.json').read_text())
    target=folder/('raw%03d'%i)
    target.mkdir(parents=True,exist_ok=True)
    for key,view in receipt['views'].items():
        arrays=layers(ctx,req,key)
        for name in ('owner','depth','rgb'):
            assert s.digest(arrays[name])==view[name+'_sha256'],(key,i,name)
        np.savez(target/(key+'.npz'),**arrays)
        print(i,key,'verified')


if __name__=='__main__':
    ctx=s.init()
    for req in json.loads(Path(sys.argv[1]).read_text()):
        capture(ctx,req,s.HERE/'masks')
