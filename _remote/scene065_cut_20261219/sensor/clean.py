"""Optional live cleanup. PNG paths and hashes refer to the final pixels.
Writes immutable native observations below out/native/ for independent audit.
"""
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
from PIL import Image
import service as s
from road import Ground, repair, sha

class Features(s.Exposure):
    """Capture the static contribution and the old position at this same target view."""
    scratch=None
    target=None

    def _query(self,shift,motions,removed,ids):
        if self.target not in motions:
            return super()._query(shift,motions,removed,ids)
        out=super()._query(shift,motions,removed,(0,))
        same={tag:T for tag,T in motions.items() if tag!=self.target}
        shadow=self.last_shadow
        prior=super()._query(shift,same,removed,None)
        self.last_shadow=shadow
        self.scratch.append(dict(owner=out['owner'],depth=out['depth'],rgb=out['rgb'],
                     dynamic=out['alpha']-out['parts'][0]['visible'],a17_prior=prior['owner']==self.target))
        return out

def write_rgb(path,rgb):
    if not path.exists():
        tmp=path.with_suffix('.%s.tmp'%os.getpid())
        Image.fromarray(rgb).save(tmp,format='PNG',compress_level=1)
        tmp.replace(path)
    with Image.open(path) as im:
        s.check(im.mode=='RGB' and np.array_equal(np.asarray(im),rgb),'Destination has different pixels')

class Cleaner:
    def __init__(self):
        self.ground=Ground()
        self.ctx=s.init()
        # Local subclass in this dedicated process only. The native launcher is unchanged.
        s.Exposure=Features
        Features.target=self.ctx.tags['a17']
        self.files={fn:sha(s.HERE/fn) for fn in ('clean.py','service.py','road.py')}

    def respond(self,req):
        tic=time.perf_counter()
        root=Path(req['out'])
        s.check(root.is_absolute() and root==root.resolve() and s.JOB in root.parents,'Bad output')
        Features.scratch=[]
        result=s.render(self.ctx,dict(req,out=str(root/'native')))
        meta=result['views']
        i=req['raw']
        atlas=None
        if 'a17' in result['edited']:
            s.check(len(Features.scratch)==3,'Missing auxiliary raster')
            atlas=self.ground.atlas(i)
        for k,key in enumerate(s.na.g.CAMS):
            short=key[4:].lower()
            v=meta[short]
            dst=root/(short+'.png')
            if Features.scratch:
                a=Features.scratch[k]
                for name in ('rgb','owner','depth'):
                    s.check(v[name+'_sha256']==s.digest(a[name]),'Wrong layer for '+name)
                image,weight,audit=repair(a,v,atlas,np.asarray(req['actors']['a17']))
                audit['weight_sha256']=s.digest(weight)
            else:
                with Image.open(v['path']) as im:
                    image=np.array(im)
                audit=dict(changed_px=0,changed_protected_px=0,reason='a17 follows log')
            write_rgb(dst,image)
            v.update(path=str(dst),native_sha256=v['sha256'],native_rgb_sha256=v['rgb_sha256'],
                     sha256=sha(dst),rgb_sha256=s.digest(image),repair=audit)
        Features.scratch=[]
        receipt=root/'sensor.json'
        result.update(renderer='native_35k_gpu_causal_ground_color',
                      native_receipt_sha256=result.pop('receipt_sha256'),cleanup_sources=self.files,
                      road_atlas=atlas['audit'] if atlas else None)
        result.pop('seconds')
        peak=result.pop('peak_bytes')
        buf=json.dumps(result,allow_nan=False,sort_keys=True)+'\n'
        if receipt.exists():
            s.check(receipt.read_text()==buf,'Destination bound to another request')
        else:
            tmp=receipt.with_suffix('.%s.tmp'%os.getpid())
            tmp.write_text(buf)
            tmp.replace(receipt)
        return dict(result,seconds=time.perf_counter()-tic,peak_bytes=peak,
                    receipt_sha256=sha(receipt))

if __name__=='__main__':
    pipe=os.fdopen(os.dup(1),'w',buffering=1)
    os.dup2(2,1)
    cleaner=Cleaner()
    for line in sys.stdin:
        try:
            ans=cleaner.respond(json.loads(line))
        except Exception as exc:
            traceback.print_exc()
            ans=dict(ok=False,error=str(exc))
        print(json.dumps(ans,allow_nan=False),file=pipe,flush=True)
