"""Cold reload and export old physical views. Export additional deletion probes separately."""
from fixed import *
from types import SimpleNamespace
import numpy as np
from PIL import Image

def export(name,p,out,mode):
    root,r=G/name,R
    loaders(out)
    sys.path[:0]=[str(r/'code')]
    import train,torch
    from phase_barrier import phase
    from pair_render import settings
    torch.set_num_threads(2)
    smoke=mode=='smoke'
    info=read(p.with_suffix('.pt.json'))
    assert info['method']=='SH' and info['sha256']==sha(p)
    cli=SimpleNamespace(method='SH',phase='formal',until=info['step'],resume=str(p),
        shared=False,evaluate_only=True,shadow_objective='domain',shadow_geometry='R',checkpoint_only=True,full_interface=False)
    out.mkdir()
    (out/'pred').mkdir()
    (out/'delete').mkdir()
    scene,b,_,counts,_,step,_=train.setup(cli,out,write_restore_probe=False)
    assert step==info['step'] and not counts['smoke'] and b.shadow_enabled and b.bank.enabled_residual
    assert not b.args.neg_fov and b.handoff is None
    assert step==({'10k':10000,'15k':15000}[name] if not smoke else 10111)
    def picture(cam,path):
        x=b.render(cam,aux=False)['render']
        assert x.shape==(3,320,480) and torch.isfinite(x).all()
        a=np.rint(x.clamp(0,1).permute(1,2,0).cpu().numpy()*255).astype('B')
        gt=np.rint(cam.original_image.permute(1,2,0).cpu().numpy().clip(0,1)*255).astype('B')
        keep=cam.valid_pixels.cpu().numpy().reshape(320,480).astype(bool)
        psnr=float(-10*np.log10(np.square(a[keep].astype('d')-gt[keep]).mean()/255**2))
        assert math.isfinite(psnr)
        Image.fromarray(a).save(path)
        return x,dict(file=path.name,sha256=sha(path),valid_psnr=psnr)
    views=[]
    with torch.no_grad(),phase(True,'cold_export'):
        for i in ([39,44,49,79,119,184] if smoke else range(4,199,5)):
            for c in CAMS:
                cam=b.scene.get_physical(i,c)
                assert cam.raw==i and cam.camera_name==c
                filename=f'{i:03d}_{c}.png'
                current=settings(cam,b.args,b.static.active_sh_degree)
                xy=[current.tanfovx,current.tanfovy]
                actual=[240/float(cam.fx),160/float(cam.fy)]
                assert np.array_equal(np.float32(xy),np.float32(actual))
                x,meta=picture(cam,out/'pred'/filename)
                row=dict(raw=i,camera=c,held=i%5==4,output=meta,tan=xy)
                if i==119 and c=='CAM_FRONT':
                    d=b.render(cam,aux=False,delete=10)['render']
                    row['delete_a9']=float((x-d).abs().mean())
                    parts,full=b.contributions(cam)
                    row['composition_mae']=float((sum(parts.values())-full).abs().mean())
                    assert row['composition_mae']<1.e-4 and row['delete_a9']>0
                if not smoke and i in (49,119,134,154,174,194) and c in ('CAM_FRONT_RIGHT','CAM_FRONT'):
                    d=b.render(cam,aux=False,delete=4)['render']
                    assert torch.isfinite(d).all()
                    target=out/'delete'/filename
                    Image.fromarray(np.rint(d.clamp(0,1).permute(1,2,0).cpu().numpy()*255).astype('B')).save(target)
                    row['delete_a3']=dict(sha256=sha(target),mae=float((x-d).abs().mean()*255))
                views.append(row)
            if i%25==19:print('views',len(views),flush=True)
        from native_eval import capture
        capture(b,'smoke' if smoke else 'H15',p)
        if not smoke:
            run=mod('frozen_extra',BASE/'export_extra.py').run
            run(b,root,sha(p))
            sys.path.insert(0,str(A))
            collect=mod('scale_color',A/'colors/capture.py').collect
            measure=mod('scale_mass',A/'geometry/mass.py').measure
            measure(b,name,sha(p))
            collect(b,p,out)
    assert (out/'transform.json').is_file()
    assert len(views)==(18 if smoke else 117)
    save(out/'manifest.json',dict(name=name,checkpoint=sha(p),step=step,smoke=smoke,views=views,
        mean_valid_psnr=float(np.mean([v['output']['valid_psnr'] for v in views]))))

if __name__=='__main__':export(sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]),sys.argv[4])
