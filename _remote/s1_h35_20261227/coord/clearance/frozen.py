"""Frozen readout ablation using a mask fixed only by training measurements. Do not modify an optimizer or checkpoint."""
import sys,os,math
from pathlib import Path
A=Path(__file__).resolve().parent
sys.path.insert(0,str(A.parents[1]/'scale_z/views'))
import capture as c
from capture import z,sha,read,save,np,cv2
import torch
from native_rgb import get_physical_rgb,get_physical_valid
J=z.J
def run(tag,key):
    assert tag in ('Z05','Z10','Z15','Z20','Z25','Z30','Z35')
    step=int(tag[1:])*1000;torch.set_num_threads(1)
    group=J/'coord/clearance'/tag
    path=(J/'coord/trials/z1/job/formal_SH' if step==5000 else J/'scale_z'/str(step)/'run')/f'complete_{step:06d}.pt'
    base=J/'coord/eval/Z05' if step==5000 else J/'scale_z'/str(step)/'eval'
    cert=read(base/'manifest.json')
    selection=read(group/'manifest.json')
    assert selection==read(A/f'{tag}_mask.json') and sha(group/'mask.npz')==selection['mask_sha256']
    assert selection['source']==sha(A/'select_mask.py') and selection['training_raws']==[i for i in range(199) if i%5!=4]
    assert c.f.verify(path,step)['sha256']==cert['checkpoint']==selection['checkpoint']
    with np.load(group/'mask.npz') as u:uids=u['uid']
    assert uids.dtype==np.int64 and len(uids)==selection['selected'] and np.all(np.diff(uids)>0)
    out=group/key;assert out.parent==group and key.isalnum() and not out.exists()
    out.mkdir()
    for s in ['setup','depth','pred','rays']:(out/s).mkdir()
    rows,_,_=c.sources()
    b,tags,phase=c.restore(path,step,out/'setup')
    t=c.e.c;log={};rays={};files={};depth={}
    guard=out/'record.json';stages=[]
    check=dict(source=sha(__file__),tag=tag,location=str(out),checkpoint=cert['checkpoint'],selection=sha(group/'manifest.json'),
        selected=len(uids),base_manifest=sha(base/'manifest.json'),optimizer_updates=0,stages=stages)
    with torch.no_grad(),phase(True,'clearance_read_only'):
        grid=torch.stack(torch.meshgrid(torch.arange(640,dtype=torch.float32,device='cuda'),
                torch.arange(960,dtype=torch.float32,device='cuda'),indexing='ij')[::-1],dim=-1)
        idx=t.indices(b.static,uids)
        before=b.static._opacity.detach().clone()
        u0=b.static.research_uid.clone()
        assert len(u0)==selection['n_static']
        def pair(i,camname,sequence):
            stem=f'{i:03}_{camname}';row=rows[i,camname]
            cam=c.n.hi_camera(b.scene.get_physical(i,camname),grid,row)
            road=(i,camname) in c.e.c.ROAD and not sequence
            gt=c.n.to8(get_physical_rgb(i,camname).permute(1,2,0).numpy())
            valid=get_physical_valid(camname).numpy()
            a=b.render(cam,aux=False)
            orig=c.n.to8(t.image(a)[0])
            if i%5==4:
                ref=base/'pred'/(stem+'.png') if step==5000 else base/(stem+'.png')
                assert sha(ref)==cert['files'][ref.name]['native']
                diff=np.abs(cv2.imread(str(ref))[:,:,::-1].astype('i')-orig)
                assert diff.max()<=1 and diff.mean()<1.e-4
            with t.mute(b.static,idx):
                y=b.render(cam,aux=road)
                after=c.n.to8(t.image(y)[0])
                # A static occluder can only increase the transmitted actor contribution when muted.
                v=a['feature'][5:];w=y['feature'][5:]
                old,owner=v.max(0);new,owner1=w.max(0)
                switched=int(((old>=.5)&(owner!=owner1)).sum())
                reduced=int((w.gather(0,owner[None])[0]+.001<old).sum())
                error=float(torch.relu(v-w).max())
                fresh=int(((new>=.5)&(old<.5)).sum())
                if not sequence:
                    rays.update(c.e.rays(b,cam,y,tags,stem,out/'rays'))
                    files[stem+'.png']=c.e.png(out/'pred'/(stem+'.png'),after)
                    if road:
                        fields,_=c.e.deleted(b,cam,y,tags)
                        target=out/'depth'/(stem+'.npz')
                        t.archive(target,fields);depth[stem+'.npz']=sha(target)
            assert torch.equal(before,b.static._opacity) and torch.equal(b.static.research_uid,u0)
            residual=np.stack([orig,after]).astype('h')-gt
            valid_err=residual[:,valid].astype('f')
            stat=dict(i=i,camera=camname,n_valid=int(valid.sum()),changed=int(np.any(after!=orig,axis=2).sum()),
                      mae=np.abs(valid_err).mean((1,2)).tolist(),mse=np.square(valid_err).mean((1,2)).tolist(),
                      switches=switched,reduced=reduced,actor_loss_max=error,gains=fresh)
            return stat,residual[:,valid]
        def trial(name,frames):
            sequence=name=='clip';obs=[];ts=[];prev={}
            for i in frames:
                for cam in z.CAM:
                    stem=f'{i:03}_{cam}'
                    if stem in log and not sequence:continue
                    r,err=pair(i,cam,sequence)
                    if sequence:
                        if cam in prev:ts.append(np.abs(err-prev[cam]).mean((1,2)).tolist())
                        prev[cam]=err
                    else:log[stem]=r
                    obs.append(r)
            mae=np.mean([r['mae'] for r in obs],axis=0)
            tt=np.mean(ts,axis=0) if ts else None
            cnt=lambda key:sum(r[key] for r in obs)
            metrics=dict(name=name,views=len(obs),frames=list(frames),mae=mae.tolist(),
                changes=sum(r['changed']>0 for r in obs),switches=cnt('switches'),gains=cnt('gains'),reduced=cnt('reduced'),
                negative_weight_max=max(r['actor_loss_max'] for r in obs),
                temporal_mae=tt.tolist() if ts else None)
            # Paired screening only, not a fitted objective. No large identity losses allowed.
            stable=not cnt('switches') and metrics['negative_weight_max']<=.002
            ok=bool(mae[1]<=mae[0]+1.e-5 and stable and (not ts or tt[1]<=tt[0]+1.e-5))
            metrics.update(proceed=ok)
            stages.append(metrics);print(metrics,flush=True)
            if sequence:save(out/'clip.json',dict(views=obs,difference=ts))
            save(out/('screen_'+name+'.json') if ok else guard,dict(check,complete=False,views=log,opacity_restored=True))
            return ok
        if not trial('four',[44,59,64,69]):return
        if not trial('clip',range(57,72)):return
        trial('remaining',[k for k in z.HELD if k not in [44,59,64,69]])
        assert len(files)==len(log)==117 and len(rays)==108 and len(depth)==13
        save(guard,dict(check,complete=True,views=log,rays=rays,files=files,depth=depth,opacity_restored=True))
        print('DONE',tag,key)
if __name__=='__main__':
    with c.e.slot():run(*sys.argv[1:])
