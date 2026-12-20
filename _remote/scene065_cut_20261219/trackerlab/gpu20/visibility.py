"""CPU-only post-hoc a17 visibility and cross-view diagnostic. Run with python -B."""
from pathlib import Path
import sys,json,itertools
import numpy as np
import cv2
D=Path(__file__).resolve().parent
J=D.parents[1]
sys.path.insert(0,str(J))
from mvcheck import check as mv

RUNS=['sd_live_native_L1','sd_live_native_base','sd2_clean_pair_L1','sd2_recam_pair_L1',
      'sd_straight_1_L1','sd_straight_1_base']
FR='front'
CAM=('front_left',FR,'front_right')
rnd=mv.rnd

def frac(ck,i,s):
    # Log-time cuboid. Skip ratios when the near plane intersects the cuboid.
    frame=ck.frames[i]
    a=next(x for x in frame['boxes'] if x['track_id']==ck.tid)
    x,y,yaw=s['actors']['a17']
    c,sn=np.cos(yaw),np.sin(yaw)
    R=np.array([[c,sn,0],[-sn,c,0],[0,0,1]])
    center=np.array([x,y,a['xyz'][2]+frame['map_offset'][2]])
    dims=np.array(a['dimensions'])
    corners=np.array(list(itertools.product((-.5,.5),repeat=3)))*dims@R+center
    ratios=[]
    for k in CAM:
        v=s['views'][k]
        uv,z=mv.projection(v,corners)
        if max(z)<.02:
            ratios.append(None)
            continue
        if min(z)<.02:
            # The ratio to an untruncated hull is undefined if a corner is behind the camera.
            ratios.append(None)
            continue
        hull=cv2.convexHull(uv.astype('f'))
        area,_=cv2.intersectConvexConvex(hull,np.array([[0,0],[480,0],[480,320],[0,320]],'f'))
        ratios.append(rnd(np.clip(area/max(1.e-6,cv2.contourArea(hull)),0,1)))
    return ratios,(center,R,dims)

def cuboid_pair(a,b,geom):
    # Geometry-only probe independent of pixel content. Sample 4 cm grid on faces
    # simultaneously facing both cameras, intersected with their native a17 bounding rectangles.
    C,R,dims=geom
    local=np.stack([(v['T'][:3,3]-C)@R.T for v in (a,b)])
    candidates=[]
    for k in range(3):
        for sign in (-1,1):
            if not np.all(sign*local[:,k]>dims[k]/2):continue
            axes=[np.arange(-d/2+.02,d/2,.04) for d in dims]
            axes[k]=np.array([sign*dims[k]/2])
            p=np.stack(np.meshgrid(*axes),axis=-1).reshape(-1,3)
            candidates.append(p@R+C)
    if not candidates:return {'n':0}
    P=np.concatenate(candidates)
    ok=np.ones(len(P),bool)
    coords=[]
    for v in (a,b):
        x,y,r,t=v['owner_boxes']['a17']
        uv,z=mv.projection(v,P)
        ok&=(z>.02)&(uv[:,0]>=x+1)&(uv[:,1]>=y+1)&(uv[:,0]<r-1)&(uv[:,1]<t-1)
        coords.append(uv)
    if not ok.any():return {'n':0}
    def sample(v,k,j):
        return cv2.remap(v[k],coords[j][ok].astype('f')[:,None,:],None,cv2.INTER_LINEAR).astype('f')
    target=sample(b,'image',1)
    return dict(n=int(ok.sum()),**{k:rnd(np.abs(sample(a,k,0)-target).mean()) for k in ('base','image')})

def fixed_patches(a,b,right):
    i,j,label=mv.match(a,b,right)
    out={}
    for name,cls in (('static',0),('a17_rect',18)):
        cond=label==cls
        out[name]=dict(n=int(cond.sum()))
        if cond.any():
            for k in ('base','image','fixed'):
                out[name][k]=rnd(np.abs(a[k][i][cond].astype('f')-b['image'][j][cond]).mean())
    return out

def episode(ck,name):
    jpath=D.parent/'live/review'/(name+'.json')
    ref=mv.read(jpath)
    src=J/'work'/ref['name']/ref['label']
    rows=mv.read(src/'rollout.json')['states']
    assert mv.sha((src/'rollout.json').read_bytes())==ref['verification']['rollout_sha256']
    assert len(rows)==len(ref['frames'])
    log=[];maxrig=0.
    for i,(row,f) in enumerate(zip(rows,ref['frames'])):
        p=src/('raw%03d'%i)
        s=mv.read(p/'sensor.json')
        assert row['sensor']['receipt']==mv.sha((p/'sensor.json').read_bytes())
        assert row['actors']==s['actors'] and row['raw']==i==s['raw']==f['raw']
        vs=s['views']
        for k in CAM:
            v=vs[k]
            v['T']=np.array(v['T_map_camera'])
            v['K']=np.array(v['K'])
        maxrig=max(maxrig,ck.rig(i,vs))
        px=[vs[k]['owner_px']['a17'] for k in CAM]
        decision='sparsedrive' in row
        assert decision==(f['score'] is not None)
        recam=f['recam']
        ratios,g=frac(ck,i,s)
        item=dict(raw=i,decision=decision,recam=recam,owner_px=px,projected_fraction=ratios)
        log.append(item)
        if not decision:continue
        item['owner_rect']=[vs[k]['owner_boxes']['a17'] for k in CAM]
        for k,v in vs.items():
            v['base']=mv.img(p/(k+'.png'),v['sha256'])
            shown=f['views'][k]
            assert row['sparsedrive']['camera_sha256'][k]==shown['sha256']
            if k==FR and recam:
                assert shown['sha256']==row['sparsedrive']['diffused_front']
                v['image']=mv.img(p/'recam.png',shown['sha256'])
            else:
                assert shown['sha256']==v['sha256']
                v['image']=v['base']
            v['region']=mv.exclusions(v['owner_boxes'])
        assert mv.bgr({k:v['image'] for k,v in vs.items()})==f['bgr_sha256']==row['sparsedrive']['bgr_sha256']
        a=vs[FR]
        if recam:
            a['fixed'],_=mv.refine(a,[vs[k] for k in mv.SIDE],protect_all=True)
            x,y,u,t=a['owner_boxes']['a17']
            assert np.array_equal(a['fixed'][y:t,x:u],a['image'][y:t,x:u])
            item['front_a17_rect_mae']=rnd(np.abs(a['image'][y:t,x:u].astype('f')-a['base'][y:t,x:u]).mean())
        else:a['fixed']=a['base']
        for k in mv.SIDE:
            b=vs[k]
            common=a['owner_px']['a17']>0 and b['owner_px']['a17']>0
            if common or recam:
                item[k]=fixed_patches(a,b,k=='front_right')
                if common:item[k]['surface_proxy']=cuboid_pair(a,b,g)
    dec=[r for r in log if r['decision']]
    common=[r['raw'] for r in dec if sum(x>0 for x in r['owner_px'])>=2]
    return dict(review_sha=mv.sha(jpath.read_bytes()),max_rig_error=maxrig,decisions=len(dec),
                dual_owner_decisions=common,empty_decisions=[r['raw'] for r in dec if not any(r['owner_px'])],frames=log)

def main():
    assert __debug__
    ck=mv.Checks()
    out={n:episode(ck,n) for n in RUNS}
    recam=[f for f in out['sd2_recam_pair_L1']['frames'] if f['recam']]
    assert [r['raw'] for r in recam]==list(range(20,51,5))
    stat=[r[k]['static'] for r in recam for k in mv.SIDE if r[k]['static']['n']]
    avg={k:rnd(np.average([r[k] for r in stat],weights=[r['n'] for r in stat])) for k in ['base','image','fixed']}
    result=dict(camera_order=CAM,episodes=out,recam_static=dict(pairs=len(stat),n=sum(r['n'] for r in stat),**avg),
        check_sha256=mv.sha(Path(mv.__file__).read_bytes()),script_sha256=mv.sha(Path(__file__).read_bytes()),
        notes=['owner_px and owner_rect describe native 35K dominant pixels before ReCam.',
        'projected_fraction is log-time cuboid hull in exposure-specific FOV. Null when any corner crosses the near plane. Occlusion is not modeled.',
        'MAE in 8-bit channels. Static and a17_rect five-pixel patches selected from upstream 35K by mvcheck.match; base errors are selection-biased.',
        'surface_proxy samples joint facing cuboid surfaces at 4 cm spacing inside both native rectangles. It is not measured depth or an object segmentation.',
        'base is road-cleaned or native, image is actual input, fixed is offline overlap refinement protecting all vehicle rectangles. No policy rerun.'])
    print(result['recam_static'])
    print([(n,r['dual_owner_decisions'],r['empty_decisions']) for n,r in out.items()])
    for r in recam:print(r)
    mv.save(D/'visibility.json',result)
if __name__=='__main__':main()
