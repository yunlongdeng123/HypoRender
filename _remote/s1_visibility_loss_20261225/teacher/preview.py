"""A preview mask built from the same frozen student's multi-camera support.
No ground truth, pseudo-label refresh or training updates. This is not a three-teacher test.
"""
from pathlib import Path
import cv2,numpy as np,sys,json,hashlib
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parent/'online'))
import online_cache as oc
from binding import sources
cv2.setNumThreads(1)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def save(p,v):p.write_text(json.dumps(v,allow_nan=False,indent=1)+'\n')
def view(query,f):
    p=query/f['file']
    assert sha(p)==f['sha256']
    with np.load(p,allow_pickle=False) as v:
        out={k:v[k] for k in ['T_source_world_from_camera','K','depth_m','valid','rgb','static_alpha','dynamic_alpha','owner']}
    for k in ['K','T_source_world_from_camera']:assert np.array_equal(out[k],np.array(f[k]))
    out['vehicle']=cv2.dilate(((out['owner']>0)|(out['dynamic_alpha']>.01)).astype('uint8'),np.ones((7,7),'uint8'))>0
    out['static']=(out['static_alpha']>=.5)&(out['owner']==0)
    out['valid'] &= (out['depth_m']>1.)&(out['depth_m']<80.)
    out['eligible']=out['static'] & out['valid'] & ~out['vehicle']
    return out
def project(src,dst):
    v,u=np.where(src['eligible'])
    z=src['depth_m'][v,u]
    M=np.linalg.inv(dst['T_source_world_from_camera'])@src['T_source_world_from_camera']
    q=M[:3,:3]@np.linalg.solve(src['K'],np.stack([u,v,np.ones_like(u)]))*z+M[:3,3,None]
    zz=q[2]
    p=dst['K']@q
    x,y=np.rint(p[:2]/np.maximum(1.e-6,zz)).astype(int)
    h,w=src['valid'].shape
    inbound=(zz>1)&(x>=0)&(x<w)&(y>=0)&(y<h)
    x=x.clip(0,w-1);y=y.clip(0,h-1)
    ok=inbound & dst['eligible'][y,x] & (abs(dst['depth_m'][y,x]-zz)<.15+.025*zz)
    result=np.zeros_like(src['valid'])
    result[v,u]=ok
    return result
def agreement(a,b):
    def grey(x):return cv2.cvtColor(x,cv2.COLOR_RGB2GRAY).astype('f')
    def avg(x):return cv2.GaussianBlur(x,(11,11),1.5)
    x,y=grey(a),grey(b);u,v=avg(x),avg(y)
    c1,c2=2.55**2,7.65**2
    return (2*u*v+c1)*(2*(avg(x*y)-u*v)+c2)/((u*u+v*v+c1)*(avg(x*x)+avg(y*y)-u*u-v*v+c2))
def main(query,run):
    m=read(query/'manifest.json')
    assert m['raw']==77 and m['step']==5000 and m['teacher_camera']=='CAM_FRONT' and m['edited']==[]
    assert m['adapter_sha256']==sha(Path(__file__).parent/'query/view_query.py')
    assert m['crop_xywh']==[0,50,480,270] and len(m['frames'])==16
    ck=read(query.parent/'job/complete.json')
    assert m['checkpoint_sha256']==ck['sha256']
    vc=run/'output'
    receipt=read(vc/'receipt.json')
    assert receipt['gpu_forward'] and receipt['strict_load'] and receipt['ddim_steps']==50
    assert receipt['runner_sha256']==sha(Path(__file__).parent/'viewcrafter/run.py')
    out=run/'target';out.mkdir()
    rawset=sorted({77}|{i for f in m['frames'] for x in f['views'].values() for i in x['trajectory_raws']})
    assert all(i%5!=4 for i in rawset)
    spec=dict(step=m['step'],student_sha256=m['checkpoint_sha256'],**sources(query.parent/'runtime',run,receipt,m),
      seed=receipt['seed'],origin='real',edited=[],samples=[])
    rows=[]
    for i,f in enumerate(m['frames']):
        name=f'{i:03}.png'
        assert f['index']==i and receipt['input_png_sha256'][name]==f['teacher']['sha256']==sha(query/'teacher'/name)
        assert receipt['output_png_sha256'][name]==sha(vc/name)
        front=view(query,f['views']['front'])
        front['eligible'][:50]=False
        links=[project(front,view(query,f['views'][c])) for c in ['front_left','front_right']]
        seen=links[0]|links[1]
        rgb=np.zeros_like(front['rgb'])
        rgb[50:]=np.array(Image.open(vc/name).resize((480,270),Image.Resampling.LANCZOS))
        sim=np.zeros((320,480),'f')
        sim[50:]=agreement(front['rgb'][50:],rgb[50:])
        accept=sim>=.65
        edit=np.zeros_like(seen)
        valid=seen & accept
        assert not np.any(valid&front['vehicle']) and not valid[:50].any()
        assert valid.any() and np.all(front['eligible'][valid])
        pix=out/name
        masks=pix.with_suffix('.npz')
        Image.fromarray(rgb).save(pix)
        np.savez(masks,static=front['static'],visible=seen,reliable=front['valid'],vehicle=front['vehicle'],edit=edit,accepted=accept)
        pose=hashlib.sha256(json.dumps(f['views']['front'],sort_keys=True).encode()).hexdigest()
        spec['samples'].append(dict(raw=77,index=i,camera='CAM_FRONT',input_raws=rawset,pose_sha256=pose,
            reference_sha256=sha(query/'teacher'/name),target=str(pix),masks=str(masks)))
        diff=np.abs(rgb.astype('f')-front['rgb'])
        rows.append(dict(index=i,offset=f['right_m'],possible=480*270,static=int(front['eligible'].sum()),
            left=int(links[0].sum()),right=int(links[1].sum()),reprojected=int(seen.sum()),kept=int(valid.sum()),
            blocked_vehicle=int(front['vehicle'][50:].sum()),changed_mae=float(diff[50:].mean()),
            admitted_mae=float(diff[valid].mean()),admitted_ssim=float(sim[valid].mean())))
    save(run/'spec.json',spec)
    receipt=oc.publish(run/'cache',spec,dry_run=True)
    result=oc.restore(run/'cache',receipt,5000,dry_run=True)
    assert all(s['count']==r['kept'] for s,r in zip(result['samples'],rows))
    save(run/'preview.json',dict(cache=receipt,query_sha256=sha(query/'manifest.json'),inference_sha256=sha(vc/'receipt.json'),raws=rawset,rows=rows,
        teacher_views=16,student_views=48,world_edited=False,preview_only=True,source=sha(__file__)))
    print('accepted',sum(r['kept'] for r in rows),flush=True)
if __name__=='__main__':main(*(Path(n) for n in sys.argv[1:]))
