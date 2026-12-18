"""Physical cameras and the unedited 35K baseline. No diffusion or fitting."""
import json, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image
import torch
from core.spec import ROOT,RUNTIME,verify,sha
from core.person import visible,TAG,CAMS
from evaluation.ped31_eval import evaluate_frame,summarize,STAGES
from evaluation.baseline import get

def take(b,cam):
    out=b.render(cam,aux=False)
    return dict(render=out['render'],feature=torch.cat((out['feature'],visible(out))),alpha=out['alpha'])

@torch.no_grad()
def review(b,out,stage):
    from common import ACTORS
    folder=Path(out)/('review_'+stage)
    folder.mkdir(exist_ok=False)
    result=[]
    for raw in STAGES.get(stage,[39]):
        for name in CAMS:
            cam=b.scene.get_physical(raw,name)
            evidence=get(raw,name,edges=True)
            keep=take(b,cam)
            with b.person.edited(active=False):
                gone=take(b,cam)
            restored=take(b,cam)
            row=evaluate_frame(raw=raw,camera=name,train=raw%5!=4,
                keep=keep,deleted=gone,restored=restored,tags=[0]+ACTORS+[TAG],**evidence)
            result.append(row)
            if name=='CAM_FRONT' or stage=='a27' or stage=='four':
                pic=lambda p: (p['render'].detach().clamp(0,1).cpu().permute(1,2,0).numpy()*255).round().astype('uint8')
                strip=np.concatenate([evidence['reference'],evidence['before'],pic(keep),pic(gone)],1)
                Image.fromarray(strip).save(folder/f'{raw:03}_{name}.png')
            del keep,restored,gone
    report=summarize(result,stage=stage)
    report.update(step=b.step,layout=['real','old35k','new','delete31'])
    (folder/'metrics.json').write_text(json.dumps(report,allow_nan=False,indent=1))
    if not report['engineering_ok']:raise RuntimeError('identity/edit review failed: '+str(folder))
    return report

def main():
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('run',type=Path)
    ap.add_argument('--stage',choices=list(STAGES),required=True)
    opts=ap.parse_args()
    key=verify()
    if not torch.cuda.is_available():raise RuntimeError('GPU required after explicit review')
    run=opts.run.resolve()
    if run.parent.parent!=ROOT/'runs':raise ValueError('outside runs')
    if json.loads((run.parent/'smoke_passed.json').read_bytes())['binding']!=key:raise ValueError('smoke')
    ckpt=json.loads((run/'last_checkpoint.json').read_bytes())
    path=Path(ckpt['path'])
    if path.parent!=run or ckpt['step']!=5000 or sha(path)!=ckpt['sha256']:raise ValueError('checkpoint')
    out=run/('inspect_'+str(time.time_ns()))
    out.mkdir()
    sys.path[:0]=[str(RUNTIME/'code')]
    import train
    cli=SimpleNamespace(method='SH',phase='formal',output=str(out),until=5000,resume=str(path),
            shared=False,shadow_geometry='R',shadow_objective='domain',evaluate_only=True)
    _,b,_,counter,_,first,_=train.setup(cli,out,write_restore_probe=False)
    assert first==counter['optimizer_updates']==5000 and not counter['smoke']
    review(b,out,opts.stage)

if __name__=='__main__':main()
