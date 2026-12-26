"""Unmodified physical 5K, unquantized layer contributions and native RGB. No training."""
from pathlib import Path
import sys,subprocess,time,fcntl,json,os
from types import SimpleNamespace
import numpy as np
from PIL import Image
K=Path(__file__).resolve().parent
sys.path.insert(0,str(K.parent/'s1_a3_visibility_20261225'))
import anchor as m
from compact_io import install,seen
folder=m.W/K.name/'native'
def main():
    iso=m.pin()
    assert not folder.exists()
    with iso.L.LOCK.open('rb') as slot:
        fcntl.flock(slot,fcntl.LOCK_EX|fcntl.LOCK_NB)
        hw=iso.L.hardware()
        _,r=iso.setup('road')
        sys.path.insert(0,str(r/'code'))
        import train,torch,source_transform
        from phase_barrier import phase
        torch.set_num_threads(2)
        install()
        folder.mkdir()
        for k in ['pred','layers','load']:(folder/k).mkdir()
        before=m.read(m.ROOT/'job/holdout/manifest.json')
        assert before['checkpoint']==m.PIN
        old={(v['raw'],v['camera']):v for v in before['views']}
        tic=time.monotonic()
        cli=SimpleNamespace(method='SH',phase='formal',until=5000,resume=str(m.FILE),shared=False,evaluate_only=True,
            shadow_objective='domain',shadow_geometry='R',checkpoint_only=True,full_interface=False)
        try:scene,b,_,counts,_,step,_=train.setup(cli,folder/'load',write_restore_probe=False)
        finally:source_transform.reset('road','native_'+m.boot())
        assert len(seen)==199 and step==5000 and not counts['smoke'] and b.shadow_enabled and b.bank.enabled_residual
        assert b.handoff is None and not b.args.neg_fov
        imgs=[]
        def cpu(t):return np.ascontiguousarray(t.detach().permute(1,2,0).cpu().numpy())
        with torch.no_grad(),phase(True,'native_export'):
            for i in list(range(4,199,5))+[j for j in range(199) if j%5!=4]:
                for cam in m.CAM.values():
                    c=b.scene.get_physical(i,cam)
                    d=b.render(c,aux=False)
                    env=cpu(d['env_rgb']);rgb=cpu(d['raw_rgb']);alpha=cpu(d['alpha'])[:,:,0];x=cpu(d['render'])
                    assert x.shape==rgb.shape==env.shape==(320,480,3)
                    assert rgb.dtype==env.dtype==alpha.dtype==np.float32
                    diff=np.max(abs(x-(rgb+(1-alpha[:,:,None])*env)))
                    assert diff<1e-6
                    pic=np.uint8(np.rint(x.clip(0,1)*255))
                    fn=f'{i:03}_{cam}'
                    img=folder/'pred'/(fn+'.png');layer=folder/'layers'/(fn+'.npz')
                    Image.fromarray(pic).save(img)
                    np.savez(layer,rgb=rgb,env=env,alpha=alpha)
                    replay=None
                    if i%5==4:
                        src=m.ROOT/'job/holdout/pred'/img.name
                        assert m.sha(src)==old[i,cam]['output']['sha256']
                        a=np.abs(pic.astype(int)-np.asarray(Image.open(src)))
                        replay=[int(a.max()),float(a.mean())]
                        assert replay[0]<=1 and replay[1]<.0001,replay
                    imgs.append(dict(raw=i,camera=cam,name=fn,rgb=m.sha(img),layers=m.sha(layer),err=float(diff),replay=replay))
                if len(imgs)%60==0 or len(imgs)==117:print('images',len(imgs),flush=True)
        assert len(imgs)==597 and iso.verify('road')==m.BUILD
        m.save(folder/'complete.json',dict(views=imgs,hardware=hw,updates=0,checkpoint=m.PIN,
            source=m.sha(Path(__file__)),duration=time.monotonic()-tic))
        print('native_done',len(imgs),flush=True)
if __name__=='__main__':main()
