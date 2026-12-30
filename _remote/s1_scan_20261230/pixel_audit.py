"""Read-only per-view ownership and delete probes captured before releasing the GPU."""
from pathlib import Path
import json,hashlib,os
import numpy as np
import cv2
from child597 import J,R,write,sha
class Contributions:
    def __init__(self,tag,meta):
        self.path=J/(tag+'_contributions.json')
        self.meta=meta
        self.rows={}
        self.fold=J/(tag+'_probes')
        self.fold.mkdir(exist_ok=True)
    def __call__(self,b,actors,cam,row,pkg,rgb):
        import torch
        assert not torch.is_grad_enabled()
        idx=['CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT'].index(row['camera'])
        key=f"{row['raw']:03d}_{idx}"
        assert key not in self.rows
        with np.load(J/'masks'/(key+'.npz'),allow_pickle=False) as z:lab=z['physical']
        f=pkg['feature']
        assert tuple(f.shape)==(5+len(actors),640,960)
        weights=f[4:]
        alpha=pkg['alpha'][0]
        err=float((weights.sum(dim=0)-alpha).abs().max())
        assert np.isfinite(err) and err<.001
        report=dict(error=err,actors={})
        for j,code in enumerate(actors):
            core=cv2.erode((lab==code).astype('uint8'),np.ones((5,5),'uint8'),borderType=0,borderValue=0)
            if core.sum()<8:continue
            mask=torch.as_tensor(np.repeat(np.repeat(core,2,0),2,1),device=f.device,dtype=torch.bool)
            v=weights[:,mask];actor=v[j+1]
            values=torch.stack([actor,v[0],v[1:].sum(0)-actor,1-v.sum(0),(actor>=.5).float()]).mean(1)
            assert torch.isfinite(values).all()
            report['actors'][str(code-1)]=dict(pixels=actor.numel(),**dict(zip(('own','static','other','environment','majority'),values.cpu().tolist())))
        probes={'079_0':4,'079_2':4,'097_0':14,'129_2':3,'067_0':13,'154_0':21,'173_0':26,'163_0':24,'198_1':24,'161_0':23,'127_0':10}
        if key in probes:
            code=probes[key];j=list(actors).index(code)+1
            gone=b.render(cam,delete=code,aux=False)
            assert not gone['feature'][4+j].count_nonzero()
            deleted=(gone['render'].permute(1,2,0).clamp(0,1)*255).round().byte().cpu().numpy()
            pix=np.repeat(np.repeat(lab==code,2,0),2,1)
            outside=np.repeat(np.repeat(lab!=255,2,0),2,1)&~(cv2.dilate(pix.astype('B'),np.ones((19,19),'B'))>0)
            diff=np.abs(rgb.astype('f')-deleted).mean(2)
            p=self.fold/(key+'.png');ok,blob=cv2.imencode('.png',deleted[:,:,::-1]);assert ok
            if not p.exists():
                with p.open('xb') as h:h.write(blob.tobytes())
            assert p.read_bytes()==blob.tobytes()
            report.update(probe=dict(actor=code-1,inside=float(diff[pix].mean()) if pix.any() else None,
                outside=float(diff[outside].mean()) if outside.any() else None,sha256=sha(p)))
        from outside import measure
        report['outside']=measure(cam,pkg,lab,rgb,row)
        self.rows[key]=report
        return dict(closure=err)
    def finish(self):
        assert len(self.rows)==597
        write(self.path,dict(rows=self.rows,views=597,updates=0,checkpoint=self.meta['checkpoint'],code=sha(Path(__file__))))
        return sha(self.path)
