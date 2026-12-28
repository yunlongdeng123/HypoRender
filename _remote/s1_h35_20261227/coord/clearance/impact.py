"""Post-selection held-view diagnostics only. No mask writing or training access.
CUDA_VISIBLE_DEVICES='' /root/autodl-tmp/envs/drivingeditor/bin/python -Bu coord/clearance/impact.py Z05
"""
from pathlib import Path
import os,sys,argparse,json,hashlib
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.dont_write_bytecode=True
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
import numpy as np
from scipy.spatial.transform import Rotation
HERE=Path(__file__).resolve().parent
B=HERE.parents[1];J=Path('/root/autodl-tmp/_wsjob')/B.name
S=J/'coord/scene'
read=lambda f:json.loads(Path(f).read_bytes())
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
def render(state,pose,K,factor):
    # Pinhole conics from growth/probes.py. CPU candidate-only transmittance.
    # This ignores all intervening layers and is an exposure estimate, not observed RGB change.
    uvw=(state['xyz']-pose[:3,3])@pose[:3,:3]/factor
    z,op=uvw[:,2],state['op']
    ids=np.flatnonzero((z>.2)&(op>=1./255))
    out=np.ones((640,960),float)
    screen_count=0;near=np.inf
    if len(ids):
        f=np.diag(K)[:2];lim=1.3*np.array([480.,320.])/f
        xy=uvw[ids,:2]/z[ids,None]
        center=xy*f+K[:2,2]-.5
        d=np.clip(xy,-lim,lim)
        rot=Rotation.from_quat(state['rotation'][ids][:,[1,2,3,0]]).as_matrix()
        mat=(pose[:3,:3].T@rot)*state['sd'][ids,None,:]
        jac=np.concatenate([np.broadcast_to(np.eye(2),(len(ids),2,2)),-d[:,:,None]],2)*(f[None,:,None]/z[ids,None,None])
        a=jac@mat
        cov=a@a.transpose(0,2,1)+np.eye(2)*.3
        inv=np.linalg.inv(cov)
        extent=np.sqrt(2*np.log(255*op[ids].astype(float))[:,None]*np.diagonal(cov,axis1=1,axis2=2))+.001
        left=np.maximum(np.ceil(center-extent),0).astype(int)
        right=np.minimum(np.floor(center+extent)+1,[960,640]).astype(int)
        for h in np.where((right>left).all(1))[0]:
            x0,y0=left[h];x1,y1=right[h]
            xx=np.arange(x0,x1)-center[h,0]
            yy=(np.arange(y0,y1)-center[h,1])[:,None]
            s=inv[h]
            power=-.5*(s[0,0]*xx**2+2*s[0,1]*xx*yy+s[1,1]*yy**2)
            w=np.minimum(.99,op[ids[h]]*np.exp(power))
            w[w<1./255]=0.
            if not w.any():continue
            out[y0:y1,x0:x1]*=1.-w
            near=min(near,float(z[ids[h]]));screen_count+=1
    alpha=1.-out
    affected=alpha>0
    y,x=np.where(affected)
    stats=dict(n=screen_count,closest=near if screen_count else None,pixels=len(y),over_1pct=int((alpha>=.01).sum()),
        over_5pct=int((alpha>=.05).sum()),mean=float(alpha.mean()),maximum=float(alpha.max()),
        xyxy=[int(x.min()),int(y.min()),int(x.max()),int(y.max())] if len(y) else None)
    return stats,alpha
def main(tag):
    root=J/'coord/clearance'/tag
    p=root/'manifest.json'
    m=read(p)
    assert m['status']=='PASS' and m['tag']==tag
    assert sha(p)==sha(HERE/(tag+'_mask.json'))
    assert sha(root/'mask.npz')==m['mask_sha256'] and sha(root/'probes.npz')==m['aux_sha256']
    with np.load(root/'mask.npz') as mask,np.load(root/'probes.npz') as f:
        uid=mask['uid']
        take=f['candidate']
        assert np.array_equal(uid,f['uid'][take]) and len(uid)==m['selected']
        state={k:f[k][take] for k in ('xyz','sd','rotation','op')}
    # Held metadata and diagnostics enter only after verifying the completed mask.
    sys.path.insert(0,str(B.parent/'s1_d_hires_20261227'))
    import depth_score as ds
    grids=ds.grids(ds.load_meta())
    T=np.loadtxt(J/'coord/D/runtime/inputs/transform_matrix.txt')
    fac=np.linalg.norm(T[:3,0])
    views={(v['raw'],v['camera']):v for v in read(S/'views.json') if v['raw']%5==4}
    assert len(views)==117 and set(m['training_raws']).isdisjoint(i for i,c in views)
    rows=[];road=[]
    for i in range(4,199,5):
        cams=[]
        for k,name in enumerate(m['cameras'],1):
            row=views[i,name]
            pose=T@row['T_source_world_from_camera']
            pose[:3,:3]/=fac
            K=np.diag([2.,2.,1.])@row['K']
            rec,alpha=render(state,pose,K,fac)
            cams.append(rec)
            if i in ds.FOUR and k in (1,3):
                q=grids[i,k]['native']
                sel=np.isin(q['beam'],grids[i,4-k]['native']['beam'])
                w=alpha[q['y'][sel],q['x'][sel]]
                road.append(dict(raw=i,camera=name,n=len(w),mean=float(w.mean()),hit=int((w>0).sum())))
        rows.append(dict(raw=i,views=cams,sum_means=sum(q['mean'] for q in cams),
            affected_cameras=sum(q['n']>0 for q in cams),pixels=sum(q['pixels'] for q in cams)))
    assert len(rows)==39 and sum(r['n'] for r in road)==1780
    rank=[r['raw'] for r in sorted(rows,key=lambda a:-a['sum_means']) if r['pixels']]
    result=dict(tag=tag,checkpoint=m['checkpoint'],source=sha(__file__),mask=m['mask_sha256'],manifest=sha(p),
       views=sha(S/'views.json'),resolution=[960,640],camera_order=m['cameras'],ranking=rank,affected_raw_count=len(rank),
       affected_views=sum(r['affected_cameras'] for r in rows),rows=rows,road_pairs=road,
       note='Mask-only physical conic opacity with a 0.2 m near clip and 1/255 contribution cutoff. Scores omit other layers and transmittance occlusion. They estimate potentially affected pixels and do not measure model differences.')
    if tag=='Z05':
        src=HERE.parent/'guard/witness67.json'
        witness=read(src)['rows']
        result['witness_postcheck']=dict(reference=sha(src),count=len(witness),selected=sum(q['uid'] in uid for q in witness))
    assert m['mask_sha256']==sha(root/'mask.npz')
    dst=HERE/(tag+'_impact.json')
    text=json.dumps(result,indent=1,allow_nan=False)+'\n'
    if dst.exists():assert dst.read_text()==text
    else:dst.write_text(text)
    for r in sorted(rows,key=lambda q:-q['sum_means'])[:15]:
        print(r['raw'],r['pixels'],[round(v['mean'],6) for v in r['views']],[q['n'] for q in r['views']])
    print('PASS',len(rank),result['affected_views'],road,sha(dst))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag',choices=[f'Z{i:02}' for i in (5,10,15,20,25,30,35)])
    main(p.parse_args().tag)
