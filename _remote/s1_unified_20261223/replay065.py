"""Cold loader / three-camera evaluation / optional legacy-grid export."""
from assemble import *
from types import SimpleNamespace
import torch
import numpy as np
from PIL import Image
sys.path.insert(0,str(R/'code'))
import train
from views065 import CAMERAS
from capture import matrix


def legacy_grid(cam,source):
    # Compare the fixed historical rectified pinhole canvas, not the new
    # central-shutter training RGB. The saved RGB target samples integer K_old.
    import copy
    v=copy.copy(cam)
    K=torch.as_tensor(source['K'],dtype=torch.float32,device=cam.camera_center.device)
    view=cam.world_view_transform.T
    V,P,C=matrix(view,K,480,320,.01,1000.)
    v.projection_matrix=matrix(torch.eye(4,device=K.device),K,480,320,.01,1000.)[1]
    v.full_proj_transform=P
    v.cx,v.cy=float(K[0,2])+.5,float(K[1,2])+.5
    return v


def canvas(x):
    rgb=(x.detach().clamp(0,1).permute(1,2,0).cpu().numpy()*255).round().astype('B')
    interp=getattr(Image,'Resampling',Image).BILINEAR
    return Image.fromarray(rgb).resize((832,555),interp).crop((0,38,832,518))


def main(path,out,engineering):
    proof=read(path.with_suffix('.pt.json'))
    assert proof['method']=='SH' and proof['sha256']==sha(path)
    out.mkdir(exist_ok=False,parents=True)
    cli=SimpleNamespace(method='SH',phase='replay' if engineering else 'formal',
        until=proof['step'],resume=str(path),shared=False,evaluate_only=True,
        shadow_objective='domain',shadow_geometry='R')
    torch.set_num_threads(2)
    scene,renderer,_,counts,_,step,_=train.setup(cli,out,write_restore_probe=False)
    assert step==proof['step'] and counts['smoke']==engineering and renderer.shadow_enabled
    assert renderer.bank.enabled_residual
    prev={(v['raw'],v['camera']):v for v in read(Path(renderer.args.front3_views))}
    rows=[]
    with torch.no_grad():
        for r in ([44,49,78,118,145,194] if engineering else range(199)):
            for name in CAMERAS:
                cam=renderer.scene.get_physical(r,name)
                pkg=renderer.render(cam,aux=False)
                im=pkg['render']
                assert im.shape==(3,320,480) and torch.isfinite(im).all()
                ok=cam.valid_pixels.to(im.device)[0]
                mse=(im.clamp(0,1)-cam.original_image.to(im.device))[:,ok].square().mean()
                assert torch.isfinite(mse)
                row=dict(raw=r,camera=name,holdout=r%5==4,corrected_psnr=float(-10*mse.clamp_min(1.e-12).log10()))
                if r in (78,118):
                    removed=renderer.render(cam,delete=10,aux=False)['render']
                    assert torch.isfinite(removed).all()
                    row['delete_a9_abs']=float((removed-im).abs().mean())
                query=legacy_grid(cam,prev[r,name])
                frame=renderer.render(query,aux=False)['render']
                assert torch.isfinite(frame).all()
                path_out=out/f'{r:03d}_{name}.png'
                canvas(frame).save(path_out)
                row.update(path=str(path_out),sha256=sha(path_out))
                rows.append(row)
    assert len(rows)==(18 if engineering else 597)
    assert any(x.get('delete_a9_abs',0)>0 for x in rows if x['camera']=='CAM_FRONT')
    save(out/'eval.json',dict(step=step,source=proof['sha256'],engineering=engineering,
        images=rows,grid='historical K integer sites; physical pose and current object exposure; '
        'corrected_psnr uses new common pinhole training observations, separate from archived benchmark'))


if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]=='smoke')

