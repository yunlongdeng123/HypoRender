"""Diagnostic using 10 post-hoc static UIDs. Tests causation at Z05 only, never applied during training."""
import os,sys
from pathlib import Path
A=Path(__file__).resolve().parent
sys.path.insert(0,str(A.parent/'scale_z/views'))
import capture as c
from capture import z,sha,read,save,np,cv2
import torch
J=Path('/root/autodl-tmp/_wsjob')/A.parent.name
path=J/'coord/trials/z1/job/formal_SH/complete_005000.pt'
old=J/'coord/eval/Z05'
def run(key):
    assert torch.cuda.is_available()
    torch.set_num_threads(1)
    out=J/'coord'/key
    assert key.startswith('test69_') and out.parent==old.parent.parent and not out.exists()
    out.mkdir()
    for s in ['setup','depth','proof']:(out/s).mkdir()
    cert=read(old/'manifest.json')
    assert c.f.verify(path,5000)['sha256']==cert['checkpoint']
    selection=read(A/'guard/witness67.json')
    assert selection['count']==len(selection['rows'])==10
    uids=np.array(sorted(i['uid'] for i in selection['rows']))
    rows,_,_=c.sources()
    b,tags,phase=c.restore(path,5000,out/'setup')
    t=c.e.c
    log={}
    with torch.no_grad(),phase(True,'fixed_z05_counterfactual'):
        grid=torch.stack(torch.meshgrid(torch.arange(640,dtype=torch.float32,device='cuda'),
                torch.arange(960,dtype=torch.float32,device='cuda'),indexing='ij')[::-1],dim=-1)
        idx=t.indices(b.static,uids)
        assert (b.static._sgcm_lineage_ids[idx]==135177).all()
        before=b.static._opacity.detach().clone()
        for i in (69,79,84,94):
            for camera in z.CAM:
                stem=f'{i:03}_{camera}'
                row=rows[i,camera]
                cam=c.n.hi_camera(b.scene.get_physical(i,camera),grid,row)
                road=camera!=z.CAM[1]
                a=b.render(cam,aux=road)
                raw=c.n.to8(t.image(a)[0])
                ref=old/'pred'/(stem+'.png')
                assert sha(ref)==cert['files'][ref.name]['native']
                diff=np.abs(cv2.imread(str(ref))[:,:,::-1].astype('i')-raw)
                assert diff.max()<=1 and diff.mean()<1.e-4
                extra={}
                if road:
                    p=old/'depth'/(stem+'.npz')
                    assert sha(p)==read(p.with_suffix('.json'))['sha256']
                    base,_=c.e.deleted(b,cam,a,tags)
                    with np.load(p) as f:
                        delta={k:float(abs(f[k]-v).max()) for k,v in base.items()}
                        assert max(delta.values())<1.e-3
                    extra['depth_check']=delta
                with t.mute(b.static,idx):
                    y=b.render(cam,aux=road)
                    changed=c.n.to8(t.image(y)[0])
                    if road:
                        fields,_=c.e.deleted(b,cam,y,tags)
                        target=out/'depth'/(stem+'.npz')
                        t.archive(target,fields)
                        extra.update(sha=sha(target))
                assert torch.equal(before,b.static._opacity)
                if i==69:
                    gt,valid=c.n.gt_for(row)
                    for n,img in zip(('real','before','after'),(gt,raw,changed)):
                        assert cv2.imwrite(str(out/'proof'/(stem+'_'+n+'.png')),img[:,:,::-1])
                    extra['rgb_mae']=[float(abs(im[valid].astype('d')-gt[valid]).mean()) for im in (raw,changed)]
                log[stem]=dict(**extra,check_before=float(diff.mean()),mae=float(abs(raw.astype('d')-changed).mean()))
                print(stem,log[stem]['mae'],flush=True)
    save(out/'gpu.json',dict(checkpoint=cert['checkpoint'],selection=sha(A/'guard/witness67.json'),uids=uids.tolist(),
        optimizer_updates=0,source=sha(__file__),opacity_restored=True,results=log))
if __name__=='__main__':
    with c.e.slot():run(sys.argv[1])
