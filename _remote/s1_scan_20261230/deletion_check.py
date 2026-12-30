"""Select each object's largest visible identity core before inspecting any reconstruction."""
from pathlib import Path
import sys,os,json,time,fcntl,subprocess,tempfile
sys.path.insert(0,str(Path(__file__).resolve().parent))
from build_runtime import J,ACT,CAMS,M,sha,save,read,put,space
import numpy as np
import cv2
cv2.setNumThreads(1)
def choose():
    coverage=read(M/'coverage.json')
    a=read(M/'manifest.json')
    assert a['actors']==ACT and len(coverage)==597
    q=read(Path(__file__).resolve().parent.parent/'s1_identity_20261230/mask_quality.json')
    assert q['bindings']['coverage.json']==sha(M/'coverage.json')
    plan=[]
    for j,actor in enumerate(ACT):
        count,k=max((v['physical']['core'][j],k) for k,v in coverage.items())
        raw,c=map(int,Path(k).stem.split('_'))
        roi=np.load(M/k,allow_pickle=False)['physical']==actor
        assert count>=8 and roi.sum()>=count
        plan.append(dict(actor=actor-1,code=actor,raw=raw,camera=CAMS[c],pixel_count=int(roi.sum()),core=count,key=k))
    assert len(plan)==16
    return dict(selection='largest 5x5 eroded physical core on 480x320; later key breaks ties',
        mask=sha(M/'manifest.json'),items=plan)
def probe(ck,plan,root):
    import render_new as rn
    ch=rn.ch
    import torch
    assert not torch.is_grad_enabled()
    tr,cap=rn.route(root)
    from native_rgb import get_physical_valid
    meta=ch.checkpoint(ck)
    step=meta['step'];assert step==10000
    cli=ch.NS(method='SH',phase='formal',until=step,resume=str(ck),shared=False,
        evaluate_only=True,shadow_objective='domain',shadow_geometry='R',checkpoint_only=True,full_interface=False)
    rows,T=rn.hist.geometry(read(ch.R/'views.json'),rn.info())
    with torch.enable_grad():
        scene,b,_,counters,origin,n,witness=tr.setup(cli,root,write_restore_probe=False)
    assert not witness and n==step==b.step==counters['optimizer_updates'] and not counters['smoke']
    assert b.shadow_enabled and b.handoff is None and read(root/'transform.json')['float32_equal']
    assert len(scene.getTrainCameras())==597 and not tr.VAL
    assert origin==meta['origin']
    manifest=read(J/'F10/manifest.json')
    assert manifest['checkpoint']==meta['sha256']
    grid=torch.stack(torch.meshgrid(torch.arange(640,device='cuda',dtype=torch.float32),
       torch.arange(960,device='cuda',dtype=torch.float32),indexing='ij')[::-1],dim=-1)
    result=[]
    controls=[b.dynamic._xyz,b.dynamic._opacity,b.dynamic._actor_id,b.static._xyz,b.static._opacity,b.bank.residual,b.shadow.strength]
    versions=[a._version for a in controls]
    for entry in plan['items']:
        actor=entry['code'];i=entry['raw'];cam=entry['camera'];name=rn.hist.name((i,cam))
        source=manifest['files'][name]
        p=J/'F10'/name
        assert sha(p)==source['native']
        before=cv2.imread(str(p))[:,:,::-1]
        view=cap.n.hi_camera(b.scene.get_physical(i,cam),grid,rows[i,cam])
        pkt=b.render(view,aux=False)
        gone=b.render(view,delete=actor,aux=False)
        channel=5+ACT.index(actor)
        assert not gone['feature'][channel].count_nonzero()
        def rgb(pkg):
            assert torch.isfinite(pkg['render']).all()
            return cap.n.to8(cap.e.c.image(pkg)[0])
        orig=rgb(pkt);after=rgb(gone)
        drift=np.abs(before.astype('f')-orig)
        assert drift.mean()<.01 and drift.max()<=2
        lab=np.load(M/entry['key'],allow_pickle=False)['physical']
        def up(m):return m.repeat(2,0).repeat(2,1)
        valid=get_physical_valid(cam).numpy().reshape(640,960).astype(bool)
        core_low=cv2.erode((lab==actor).astype('B'),np.ones((5,5),'B'),borderType=0,borderValue=1)>0
        assert int(core_low.sum())==entry['core']
        core=up(core_low&valid[::2,::2])&valid
        pix=up(lab==actor)&valid
        other=up(np.isin(lab,ACT)&(lab!=actor))&valid
        outside=valid&(cv2.dilate(pix.astype('B'),np.ones((25,25),'B'))==0)
        assert core.any() and outside.any()
        diff=np.abs(orig.astype('f')-after).mean(2)
        def avg(mask):return float(diff[mask].mean()) if mask.any() else None
        own=pkt['feature'][channel].cpu().numpy()
        rem=gone['alpha'][0].cpu().numpy()
        png=J/'delete_10k'/('a%d.png'%entry['actor'])
        ok,blob=cv2.imencode('.png',after[:,:,::-1]);assert ok;put(png,blob.tobytes())
        result.append(dict(**entry,source=source['native'],deleted=sha(png),rgb_replay_error=float(drift.mean()),core_own=float(own[core].mean()),
            remaining_alpha=float(rem[core].mean()),core_change=avg(core),body_change=avg(pix),
            companion_change=avg(other),distant_change=avg(outside),owner_channel_zero=True))
        print('verified delete',entry['actor'],entry['raw'],int(core.sum()),flush=True)
        del pkt,gone
    assert b.step==step and len(result)==16 and versions==[a._version for a in controls]
    assert ch.checkpoint(ck)==meta and not list(root.rglob('*.pt'))
    return dict(step=step,checkpoint=meta['sha256'],plan=sha(J/'delete_plan.json'),code=sha(Path(__file__)),updates=0,rows=result)
def run():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='0'
    import render_new as rn
    plan=choose()
    assert read(J/'delete_plan.json')==plan
    assert read(J/'READY_FOR_CPU.json')['boot']==Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    stop=read(J/'STOP_AT_10000.json')
    assert not (J/'PAUSE_AFTER_STAGE').exists()
    ck=Path(stop['fit'])/'10000/complete_010000.pt'
    assert sha(ck)==stop['checkpoint']
    import torch
    with rn.ch.SLOT.open('rb') as lock,tempfile.TemporaryDirectory(dir=J) as tt:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip()
        with torch.no_grad():
            result=probe(ck,plan,Path(tt))
    save(J/'delete_10k.json',result)
if __name__=='__main__':
    if sys.argv[1:]==['--plan']:
        plan=choose();save(J/'delete_plan.json',plan);print('PROBES',len(plan['items']))
    elif sys.argv[1:]==['--gpu']:run()
    else:raise SystemExit('Specify --plan or --gpu')
