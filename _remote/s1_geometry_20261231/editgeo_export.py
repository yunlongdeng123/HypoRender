"""Cold 10K edit export. One process per S10/G10, no optimizer updates.
Use drivingeditor/bin/python -IBu editgeo_export.py S10 --check|--gpu|--verify.
Set CUDA_VISIBLE_DEVICES=0 and EXPECTED_BOOT only during --gpu.
"""
import sys,os,argparse,json,shutil,tempfile,subprocess,fcntl
from contextlib import nullcontext
from pathlib import Path
SRC=Path(__file__).resolve()
HERE=SRC.parent
BASE=HERE.parent/'s1_scan_20261230'
sys.path.insert(0,str(BASE))
import actor_edit as a
from actor_edit import read,sha,digest,np,cv2,OPS
assert sha(Path(a.__file__))=='446e71831f2320492d74b675bf5c50236a31e37a654e535a50f1d3da38981140'
OUT=a.W/HERE.name/'editgeo'
HIST=a.W/BASE.name/'edits/S10'
PLAN=a.PIN
def space(extra=0):
    free=min(shutil.disk_usage(p).free for p in ('/',OUT))
    assert free>10_000_000_000+extra,free
    return free
def write(path,data):
    payload=(json.dumps(data,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    if path.exists():
        assert path.read_bytes()==payload
        return
    with tempfile.NamedTemporaryFile(dir=path.parent) as f:
        f.write(payload);f.flush();os.fsync(f.fileno());os.link(f.name,path)
def bind(tag,light):
    a.HERE=BASE if tag=='S10' else HERE
    a.J=a.W/a.HERE.name
    c=a.bind(tag,light)
    a.inventory(c)
    c.out=OUT/tag
    c.rgbs=HIST if tag=='S10' else c.out
    assert c.out.resolve()==c.out and c.rgbs.resolve()==c.rgbs
    old=read(HIST/'manifest.json')
    assert old['plan']==PLAN and old['model']=='S10' and old['status']=='PASS'
    c.hist={(r['actor'],r['raw'],r['camera']):r for r in old['rows']}
    if light:return c
    a.checkpoint(c,True)
    assert (tag=='S10')==(c.meta['sha256']==old['checkpoint'])
    c.pinset=dict(model=tag,plan=PLAN,code=sha(SRC),pins=c.pin,checkpoint=c.meta['sha256'],source_manifest=c.refpin,
           previous=sha(HIST/'manifest.json'),grid=[960,640],sample='[::2,::2]',operations=OPS,
           geometry=['owner','static_mass','alpha','z_mean_m'],layout='4x320x480 float16 little-endian',
           step=10000,optimizer_updates=0)
    return c
def where(req,key):
    return Path(req['actor'])/('%03d_%s'%(key['raw'],key['camera']))
def validate(c,req,key):
    rel=where(req,key)
    row=read(c.out/rel/'receipt.json')
    assert row['binding']==c.pinset and row['track']==req['track']
    assert (row['actor'],row['raw'],row['camera'])==(req['actor'],key['raw'],key['camera'])
    assert row['code']==req['ours_owner'] and row['mask_480']==key['mask_480']
    assert set(row['ops'])==set(OPS)
    for op,item in row['ops'].items():
        assert item['closure']<.001
        assert item['max_error']<=2 and item['mae']<.01
        assert item['offset_m']==req['offsets_world_m'].get(op,[0.,0.,0.])
        np.testing.assert_allclose(item['measured_m'],item['offset_m'],rtol=0,atol=5e-5)
        box=item['camera_box']
        axes=np.asarray(box['axes'])
        np.testing.assert_allclose(axes.T@axes,np.eye(3),rtol=0,atol=2e-5)
        assert np.all(np.asarray(box['half_m'])>0) and np.isfinite(box['center_m']).all()
        if op=='delete':assert item['owner']==0
        assert sha(c.rgbs/rel/(op+'.png'))==item['png']
        p=c.out/rel/(op+'.bin')
        assert p.stat().st_size==4*320*480*2 and sha(p)==item['bin']
    return row

def frame(c,b,r,key,cam):
    import torch
    from components import rotation
    i,name=key['raw'],key['camera'];k=i,name
    target=r['ours_owner'];actor=r['actor'];j=c.actors.index(target)
    rel=where(r,key);folder=c.out/rel
    assert folder.resolve()==folder and folder.is_relative_to(c.out)
    folder.mkdir(parents=True,exist_ok=True)
    assert not cam.legacy_front and cam.raw==i and cam.camera_name==name
    assert (cam.image_width,cam.image_height)==(960,640)
    base=b.bank.pose_for(cam)
    assert bool(base[2][j]) and not torch.is_grad_enabled() and b.shadow_enabled
    x0,_,_=a.projected(c,k,base[0][j].double().cpu().numpy())
    filename=c.rn.hist.name(k)
    result=dict(actor=actor,raw=i,camera=name,track=r['track'],code=target,
         mask_480=key['mask_480'],binding=c.pinset,ops={})
    for op in OPS:
        d=np.array(r['offsets_world_m'].get(op,[0.,0.,0.]),dtype=float)
        scope=b.translated_actor(target,(c.rot@d).tolist()) if op in ('left','right') else nullcontext()
        with scope:
            p,q,av=b.bank.pose_for(cam)
            expected=base[0].clone();expected[j]+=p.new_tensor(c.T[:3,:3]@d)
            torch.testing.assert_close(p,expected,rtol=0,atol=5e-7)
            assert torch.equal(q,base[1]) and torch.equal(av,base[2])
            x,_,_=a.projected(c,k,p[j].double().cpu().numpy())
            np.testing.assert_allclose(x-x0,d,rtol=0,atol=5.e-5)
            view=cam.world_view_transform.double().cpu().numpy()
            center=(np.r_[p[j].double().cpu().numpy(),1.]@view)[:3]/b.scale
            axes=view[:3,:3].T@rotation(q[j]).double().cpu().numpy()
            box=dict(center_m=center.tolist(),axes=axes.tolist(),K=c.rows[k]['K'],
                     half_m=(b.bank.half_dims[j].double().cpu().numpy()/b.scale).tolist())
            pkt=b.render(cam,delete=target if op=='delete' else None,aux=False)
            ft=pkt['feature'];alpha=pkt['alpha'][0]
            assert tuple(ft.shape)==(5+len(c.actors),640,960)
            closure=float((ft[4:].sum(0)-alpha).abs().max())
            owner=ft[5+j]
            assert closure<.001 and (op!='delete' or not torch.count_nonzero(owner))
            z=pkt['depth'][0]/(alpha.clamp_min(1e-6)*b.scale)
            g=torch.stack([owner,ft[4],alpha,z],0)[:,::2,::2]
            arr=g.half().contiguous().cpu().numpy().astype('<f2',copy=False)
            assert np.isfinite(arr).all() and arr[:3].min()>=-1e-4 and arr[:3].max()<=1.001
            blob=arr.tobytes()
            c.rn.hist.publish(folder/(op+'.bin'),blob)
            u8=c.cap.n.to8(a.rgb(c,pkt))
            mae=0.;peak=0
            if op=='identity':
                fixed=c.rn.hist.image(c.job/'F10'/filename,c.ref['files'][filename]['native'])
                diff=cv2.absdiff(fixed,u8);mae=float(diff.mean());peak=int(diff.max())
            if c.model=='S10':
                rgbhash=c.hist[actor,i,name]['sha256'][op]
                diff=cv2.absdiff(u8,c.rn.hist.image(HIST/rel/(op+'.png'),rgbhash))
                mae=max(mae,float(diff.mean()));peak=max(peak,int(diff.max()))
            else:
                png=c.rn.hist.png(u8)
                c.rn.hist.publish(folder/(op+'.png'),png)
                rgbhash=digest(png)
            assert peak<=2 and mae<.01,(rel,op,peak,mae)
            result['ops'][op]=dict(offset_m=d.tolist(),measured_m=(x-x0).tolist(),camera_box=box,
                 owner=float(owner.sum()),closure=closure,mae=mae,max_error=peak,png=rgbhash,bin=digest(blob))
            del pkt,ft,alpha,owner,z,g
        assert all(torch.equal(x,y) for x,y in zip(base,b.bank.pose_for(cam)))
    write(folder/'receipt.json',result)
    return validate(c,r,key)

def export(c,root):
    torch=a.setup_route(c,root);tr=c.tr
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    cli=c.ch.NS(method='SH',phase='formal',until=10000,resume=str(c.ck),shared=False,evaluate_only=True,
          shadow_objective='domain',shadow_geometry='R',checkpoint_only=True,full_interface=False)
    from torch.optim import optimizer
    def forbidden(*args,**kwargs):raise RuntimeError('No optimizer steps during read-only edits')
    if hasattr(optimizer,'register_optimizer_step_pre_hook'):guard=optimizer.register_optimizer_step_pre_hook(forbidden)
    with torch.enable_grad():
        scene,b,_,counters,origin,n,witness=tr.setup(cli,root,write_restore_probe=False)
    assert not witness and n==b.step==counters['optimizer_updates']==10000 and not counters['smoke']
    assert b.shadow_enabled and b.handoff is None and b.bank.enabled_residual and not b.args.neg_fov
    assert read(root/'transform.json')['float32_equal'] and len(scene.getTrainCameras())==597 and not tr.VAL
    assert origin==c.meta['origin'] and list(b.bank.actor_ids)==c.actors==list(b.shadow.actor_ids)
    np.testing.assert_allclose(b.bank.transform,c.T,rtol=0,atol=1e-8)
    assert abs(b.scale-c.scale)<1e-9
    start=a.stamp(b)
    rows=[]
    with torch.no_grad(),tr.phase(True,'paired_geometry_edits'):
        grid=torch.stack(torch.meshgrid(torch.arange(640,device='cuda',dtype=torch.float32),
              torch.arange(960,device='cuda',dtype=torch.float32),indexing='ij')[::-1],dim=-1)
        for r in c.plan['requests']:
            free=space((210-len(rows))*10_000_000)
            for v in r['keys']:
                if (c.out/where(r,v)/'receipt.json').exists():rows.append(validate(c,r,v));continue
                k=v['raw'],v['camera']
                cam=c.cap.n.hi_camera(b.scene.get_physical(*k),grid,c.rows[k])
                rows.append(frame(c,b,r,v,cam))
            assert start==a.stamp(b) and b.step==10000
            print('EDIT',c.model,r['actor'],len(rows),'of 210','free',free,flush=True)
        torch.cuda.synchronize()
    assert c.ch.checkpoint(c.ck)==c.meta and not list(root.rglob('*.pt'))
    assert b.step==counters['optimizer_updates']==10000 and a.stamp(b)==start and len(rows)==210
    write(c.out/'manifest.json',dict(**c.pinset,status='PASS',rows=rows))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=['S10','G10'])
    mode=p.add_mutually_exclusive_group(required=True)
    for opt in ('check','gpu','verify'):mode.add_argument('--'+opt,action='store_true')
    x=p.parse_args()
    assert sys.flags.isolated and os.environ.get('CUDA_VISIBLE_DEVICES')==('0' if x.gpu else '')
    print('SPACE',space(),flush=True)
    a.protect()
    c=bind(x.model,x.check)
    if x.check:
        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            torch=a.setup_route(c,Path(tmp))
            assert not torch.cuda.is_initialized()
        print('ROUTE_OK',x.model,sha(SRC))
        return
    if x.gpu:
        assert os.environ['EXPECTED_BOOT']==Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        with c.ch.SLOT.open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip()
            c.out.mkdir(exist_ok=True)
            if not (c.out/'manifest.json').exists():
                with tempfile.TemporaryDirectory(dir=c.out) as tmp:export(c,Path(tmp))
    rows=[validate(c,r,v) for r in c.plan['requests'] for v in r['keys']]
    assert len(rows)==210 and read(c.out/'manifest.json')==dict(**c.pinset,status='PASS',rows=rows)
    print('VERIFIED',c.model,len(rows)*4,sha(c.out/'manifest.json'),flush=True)
if __name__=='__main__':main()
