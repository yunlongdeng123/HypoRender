"""Cold restore of the 199-time B6 from its complete checkpoint. No optimizer steps."""
from pathlib import Path
import sys,os,math,fcntl,subprocess,argparse,tempfile
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import child597 as ch
from child597 import J,R,read,sha,write
import render_hist597 as hist
import numpy as np
import cv2
cv2.setNumThreads(1)
def info():
    v=R/'views.json'
    from history_binding import verify_read_only
    verify_read_only(ch.pins())
    assert all(sha(p)==h for p,h in hist.PINS.items())
    return dict(runtime=str(R),views_path=str(v),views_sha=sha(v),training_views=597,training_split='all_597',
                code=sha(__file__),pins=sha(ch.LOCK))
def route(scratch):
    tr=ch.bind(scratch,training=False)
    sys.path.insert(0,str(ch.C))
    import capture as cap
    from native_rgb import get_physical_rgb
    assert Path(cap.__file__)==ch.C/'capture.py'
    assert cap.f.R==R and tr.ROOT==R
    assert not tr.torch.cuda.is_initialized()
    return tr,cap
def preview(cap,b,rows,step):
    import torch
    from native_rgb import get_physical_rgb,get_physical_valid
    grid=torch.stack(torch.meshgrid(torch.arange(640,device='cuda',dtype=torch.float32),
       torch.arange(960,device='cuda',dtype=torch.float32),indexing='ij')[::-1],dim=-1)
    result=[]
    for i in [4,78,79,80,119,194]:
        for c in hist.CAMS:
            cam=cap.n.hi_camera(b.scene.get_physical(i,c),grid,rows[i,c])
            assert not cam.legacy_front and (cam.image_width,cam.image_height)==(960,640)
            pkg=b.render(cam,aux=False)
            assert torch.isfinite(pkg['render']).all()
            rgb=cap.n.to8(cap.e.c.image(pkg)[0])
            gt=get_physical_rgb(i,c).permute(1,2,0).numpy()
            ok=get_physical_valid(c).numpy()
            mse=float(np.square(rgb[ok].astype('d')/255.-gt[ok]).mean())
            assert rgb.shape==gt.shape==(640,960,3) and math.isfinite(mse) and 0<mse<1
            result.append(dict(raw=i,camera=c,psnr=-10*math.log10(mse),digest=hist.digest(rgb.tobytes())))
    torch.cuda.synchronize()
    assert b.step==step and len(set(i['digest'] for i in result))==18
    return result
def run(p,tag,proof):
    assert os.environ['CUDA_VISIBLE_DEVICES']=='0'
    assert os.environ['EXPECTED_BOOT']==Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    m=ch.checkpoint(p)
    step=m['step']
    assert m['method']=='SH' and step in [2001,5000,10000,15000,20000,25000]
    assert read(p.parent/'bound.json')['pins']==sha(ch.LOCK)
    smoke=step==2001
    if tag:
        assert not smoke and tag=='F'+str(step//1000)
    meta=dict(info(),step=step,checkpoint=m['sha256'],checkpoint_path=str(p))
    rows,_=hist.geometry(read(meta['views_path']),meta)
    with ch.SLOT.open('rb') as f,tempfile.TemporaryDirectory(prefix='.cold-',dir=J) as tmp:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip()
        root=Path(tmp)
        tr,cap=route(root)
        torch=tr.torch
        assert torch.cuda.is_available() and torch.cuda.device_count()==1
        cli=ch.NS(method='SH',phase='smoke' if smoke else 'formal',until=step,resume=str(p),shared=False,
             evaluate_only=True,shadow_objective='domain',shadow_geometry='R',checkpoint_only=True,full_interface=False)
        scene,b,_,counters,origin,n,witness=tr.setup(cli,root,write_restore_probe=False)
        assert not witness and n==step==b.step==counters['optimizer_updates'] and counters['smoke']==smoke
        assert b.shadow_enabled and b.handoff is None and read(root/'transform.json')['float32_equal']
        assert len(scene.getTrainCameras())==597 and not tr.VAL
        assert origin==m['origin']
        point_counts={str(i):int((b.dynamic._actor_id==i).sum()) for i in tr.ACTORS}
        result=dict(meta,updates=0,status='PASS',smoke=smoke,tag=tag,actors=point_counts)
        with torch.no_grad(),tr.phase(True,'physical_597_checkpoint'):
            if tag:
                hook=hist.mod('new_dense_a3',hist.DENSE).Dense(tag,meta)
                hist.render_all(b,tr.ACTORS,cap,rows,tag,J/tag,meta,per_view=hook)
                result.update(dense=hook.finish(),manifest=sha(J/tag/'manifest.json'),views=597)
            else:
                vals=preview(cap,b,rows,step)
                result.update(preview=vals,mean_psnr=np.mean([v['psnr'] for v in vals]).item(),views=18)
        assert b.step==step and m==ch.checkpoint(p) and not list(root.rglob('*.pt'))
        assert proof.is_relative_to(J) and proof.resolve()==proof
        write(proof,result)
        print('COLD_PASS',step,result['views'],result.get('mean_psnr'),sha(proof),flush=True)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--proof',type=Path)
    parser.add_argument('--tag')
    a=parser.parse_args()
    hist.space(2_000_000_000)
    if a.check:
        assert os.environ['CUDA_VISIBLE_DEVICES']==''
        with tempfile.TemporaryDirectory(dir=J) as d:
            tr,cap=route(Path(d))
            rows,T=hist.geometry(read(R/'views.json'),info())
            from native_rgb import get_physical_rgb
            assert list(get_physical_rgb(79,'CAM_FRONT').shape)==[3,640,960]
            assert not tr.torch.cuda.is_initialized()
            print('PASS',len(rows),T.shape,cap.n.__file__,tr.ROOT)
    else:
        run(a.checkpoint,a.tag,a.proof)
if __name__=='__main__':main()
