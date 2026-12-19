"""Read a verified 5K run. Evaluate independent colour layers and pose/translation controls."""
import argparse
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import torch


def load(p):
    return json.loads(p.read_bytes())


@torch.no_grad()
def controls(bundle, stamp):
    from core.person import TAG, CAMS, visible
    results=[]
    for raw,other in ((38,77),(51,58),(58,51),(77,38)):
        for name in CAMS:
            cam=bundle.scene.get_physical(raw,name)
            def render():
                p=bundle.render(cam,aux=False)
                return p['render'],visible(p)
            img,mass=render()
            parts,reassembled=bundle.contributions(cam)
            assert 'ped31' in parts
            close=(sum(parts.values())-reassembled).abs().max().item()
            match=(img-reassembled).abs().max().item()
            unoccluded=bundle.independent(cam,TAG)['alpha']
            excess=(mass-unoccluded).clamp_min(0).max().item()
            with bundle.person.edited(active=False):
                deleted,none=render()
                deleted_layer,_=bundle.contributions(cam)
                empty=deleted_layer['ped31'].abs().max().item()
            with bundle.person.edited(translation_m=(.4,0,0)):
                moved,_=render()
            with bundle.person.edited(pose_source=other):
                posed,_=render()
            restored,restored_owner=render()
            restore=max((restored-img).abs().max().item(),(restored_owner-mass).abs().max().item())
            residual=none.abs().max().item()
            changes=[(img-t).abs().amax(0) for t in (deleted,moved,posed)]
            pixels=[int((c>1/255).sum()) for c in changes]
            row=dict(raw=raw,camera=name,pose_source=other,layer_sum_error=close,render_error=match,
                     restore_error=restore,deleted_layer_max=empty,deleted_owner_max=residual,
                     isolated_mass=float(unoccluded.sum()),scene_mass=float(mass.sum()),
                     visible_rgb_peak=float(parts['ped31'].abs().max()),excess_alpha=excess,
                     delete_pixels=pixels[0],translation_pixels=pixels[1],pose_pixels=pixels[2])
            ok=max(close,match,empty,residual,restore)<=1.e-5
            if name=='CAM_FRONT':
                ok=ok and row['visible_rgb_peak']>1.e-5 and min(pixels)>0
            else:
                ok=ok and max(pixels)==0 and row['visible_rgb_peak']<=1.e-5
            row['ok']=ok
            results.append(row)
    return dict(stamp,views=len(results),engineering_ok=all(x['ok'] for x in results),
                rows=results,units='RGB [0,1], changed pixels above 1/255, translation 0.4 m',
                scope='four original timestamps, independent edit controls, no diffusion or optimization')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('run',type=Path)
    p.add_argument('--clips',nargs='*',choices=['sequence','edge_clip'],default=[])
    args=p.parse_args()
    run=args.run.resolve(strict=True)
    job=run.parents[2]
    sys.path[:0]=[str(job),str(job/'runtime/code')]
    from core.spec import verify,sha,ROOT
    from core.review import review
    import train
    key=verify()
    assert ROOT==job and (run.name=='sh_5k' or run.name.startswith('sh_5k_retry')) and run.parent.parent==ROOT/'runs'
    assert Path(load(run.parent/'formal.json')['checkpoint']).parent==run
    assert load(run.parent/'smoke_passed.json')['binding']==key==load(run.parent/'formal.json')['binding']
    ck=load(run/'last_checkpoint.json')
    path=Path(ck['path'])
    assert path.parent==run and ck['step']==5000 and sha(path)==ck['sha256']
    out=run/('inspect_'+str(time.time_ns()))
    out.mkdir()
    cli=SimpleNamespace(method='SH',phase='formal',output=str(out),until=5000,resume=str(path),
        shared=False,shadow_geometry='R',shadow_objective='domain',evaluate_only=True)
    _,bundle,_,counter,_,first,_=train.setup(cli,out,write_restore_probe=False)
    assert first==counter['optimizer_updates']==5000 and not counter['smoke']
    from paired import paired
    with torch.no_grad():
        validation=paired(bundle)
    (out/'paired.json').write_text(json.dumps(validation,allow_nan=False,indent=2))
    rec=controls(bundle,dict(binding=key,step=first,checkpoint=ck['sha256'],script=sha(__file__),
                             paired=validation))
    (out/'layer_edit.json').write_text(json.dumps(rec,allow_nan=False,indent=2))
    print('CONTROL_CHECK',out,rec['engineering_ok'],flush=True)
    assert rec['engineering_ok']
    for clip in args.clips:
        review(bundle,out,clip)
        print('CLIP_CHECK',out,clip,flush=True)


if __name__=='__main__':
    main()
