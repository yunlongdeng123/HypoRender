"""Frozen 20k inference only. Dense layers stay on the experiment volume."""
import os,sys,fcntl,tempfile,subprocess,hashlib,json,shutil,time
from pathlib import Path
H=Path(__file__).resolve().parent
G=H.parent/'s1_geometry_20261231'
sys.path.insert(0,str(G))
import render_new as rr
from render_new import ch,J,R,hist,sha,read,np,cv2
D=J/'review20/health20'
CK='084ec2511c6e08eecdd118aa2e64953a1ded7a675f2c37085754d31afc74b4b5'
proof=read(J/'review20/F20.json')
file=Path(proof['checkpoint_path'])
def free(extra=0):
    assert __debug__ and (J/'scale25/PAUSE_AFTER_STAGE').is_file()
    n=min(shutil.disk_usage(q).free for q in ('/',J,D))
    assert n>10**10+extra
    return n
def dump(dst,**fields):
    with tempfile.NamedTemporaryFile(dir=D/'layers',delete=False) as out:
        np.savez(out,**fields)
    os.replace(out.name,dst)
    return sha(dst)
def main():
    gpu=sys.argv[1:]==['--gpu']
    assert gpu or sys.argv[1:]==['--check']
    free(8_500_000_000)
    assert os.environ['CUDA_VISIBLE_DEVICES']==('0' if gpu else '')
    ck=ch.checkpoint(file)
    assert proof['checkpoint']==ck['sha256']==CK and ck['step']==20000 and ck['method']=='SH'
    assert proof['code']==sha(G/'render_new.py') and proof['manifest']==sha(J/'F20/manifest.json')
    meta=dict(rr.info(),step=20000,checkpoint=CK,checkpoint_path=str(file))
    manifest=read(J/'F20/manifest.json')
    assert manifest['checkpoint']==CK and meta['pins']==proof['pins']==read(file.parent/'bound.json')['pins']
    rows,T=hist.geometry(read(meta['views_path']),meta)
    with ch.SLOT.open('rb') as lock,tempfile.TemporaryDirectory(prefix='.health-',dir=D) as tmp:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        root=Path(tmp)
        tr,cap=rr.route(root)
        torch=tr.torch
        if not gpu:
            assert not torch.cuda.is_initialized() and len(rows)==597
            print('CPU preflight PASS',CK,len(rows));return
        assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip()
        assert torch.cuda.device_count()==1
        cli=ch.NS(method='SH',phase='formal',until=20000,resume=str(file),shared=False,evaluate_only=True,shadow_objective='domain',
                 shadow_geometry='R',checkpoint_only=True,full_interface=False)
        scene,b,_,counters,origin,n,witness=tr.setup(cli,root,write_restore_probe=False)
        assert not witness and n==b.step==counters['optimizer_updates']==20000 and not counters['smoke']
        assert b.shadow_enabled and b.handoff is None and read(root/'transform.json')['float32_equal']
        assert origin==ck['origin'] and len(scene.getTrainCameras())==597 and not tr.VAL
        assert list(tr.ACTORS)==list(b.args.dynamic_actor_ids)
        state=[b.static._xyz,b.dynamic._xyz,b.static._scaling,b.dynamic._scaling,b.static._opacity,b.dynamic._opacity,b.bank.residual,b.shadow.strength]
        versions=[t._version for t in state]
        files={};start=time.monotonic()
        with torch.no_grad(),tr.phase(True,'physical_597_checkpoint'):
            grid=torch.stack(torch.meshgrid(torch.arange(640,device='cuda',dtype=torch.float32),torch.arange(960,device='cuda',dtype=torch.float32),indexing='ij')[::-1],dim=-1)
            codes=torch.tensor([0,*tr.ACTORS],device='cuda',dtype=torch.long)
            def rgb8(a):return (a.permute(1,2,0).clamp(0,1)*255).round().byte().contiguous().cpu().numpy()
            for index,key in enumerate(hist.ALL):
                i,c=key;k=hist.CAMS.index(c);row=rows[key];f=f'{i:03}_{k}.npz';dst=D/'layers'/f
                assert index==3*i+k
                cam=cap.n.hi_camera(b.scene.get_physical(i,c),grid,row)
                assert not cam.legacy_front and cam.raw==i and cam.camera_name==c and abs(row['model_timestamp']-cam.timestamp)<1e-7
                z=b.render(cam,aux=True)
                rgb=cap.n.to8(cap.e.c.image(z)[0])
                ref=manifest['files'][hist.name(key)]
                assert ref['image_index']==index and ref['rgb']==hashlib.sha256(rgb.tobytes()).hexdigest(),key
                weights=z['feature'][4:]; alpha=z['alpha'][0]
                assert weights.shape==(len(codes),640,960) and torch.max(torch.abs(weights.sum(0)-alpha))<.001
                with np.load(J/'masks'/f,allow_pickle=False) as q:lab=q['physical']
                label=torch.from_numpy(lab).to('cuda').repeat_interleave(2,0).repeat_interleave(2,1)
                own=(weights*(codes[:,None,None]==label[None])).sum(0)
                dyn=weights[1:].sum(0)
                lead,winner=weights[1:].max(0)
                depth=z['depth'][0]/alpha.clamp_min(1e-6)/b.scale
                assert torch.isfinite(depth).all()
                depth=torch.where(alpha>.50,depth,torch.zeros_like(depth))
                isolated=z['render_d']-(1-z['dynamic_alpha'])*z['env_rgb']
                small=torch.stack([alpha,dyn,lead,own,z['static_alpha'][0]]).clip(0,1)
                assert torch.isfinite(small).all() and torch.isfinite(isolated).all() and torch.isfinite(z['render_s']).all()
                data=dict(static=rgb8(z['render_s']),dynamic=rgb8(isolated),depth=depth.float().cpu().numpy(),
                          prob=small.half().cpu().numpy(),owner=codes[winner+1].byte().cpu().numpy())
                files[f]=dict(sha=dump(dst,**data),raw=i,cam=k,rgb=ref['rgb'])
                del z,weights,own,alpha,lead,winner,dyn,small,isolated,depth,data
                if (index+1)%30==0 or index in [0,596]:print('FRAME',index+1,round(time.monotonic()-start,1),free(),flush=True)
        torch.cuda.synchronize()
        assert versions==[t._version for t in state] and b.step==20000 and len(files)==597
        assert ch.checkpoint(file)==ck and not list(root.rglob('*.pt'))
        rec=dict(step=20000,updates=0,exact_rgb=597,source=sha(H/'capture20.py'),checkpoint=CK,manifest=proof['manifest'],
          actors=list(map(int,tr.ACTORS)),scale=float(b.scale),files=files,elapsed=time.monotonic()-start)
        (D/'layers.json').write_text(json.dumps(rec,separators=(',',':'),sort_keys=True)+'\n')
        print('PASS',len(files),free())
if __name__=='__main__':main()
