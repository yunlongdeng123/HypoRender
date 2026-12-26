"""Check fixed front supervision against hidden road support. Does not modify the model or read training RGB."""
from fixed import *
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0,str(A/'geometry'))
import evaluate_road as road
from inputs import m,logs,NAMES,sp,cv2
def stats(x):
    return dict(n=len(x),p50=float(np.median(x)),p95=float(np.percentile(x,95)),
                within_m={str(t):int((x<=t).sum()) for t in (.10,.25,.50,1.)})
def run():
    j=read(A/'records/run.json')
    routes={};seen=set()
    for arm in ['10k','15k']:
        p=G/arm/'job/formal_SH/steps.jsonl'
        assert sha(p)==j['stages'][arm]['log']
        entries=[json.loads(s) for s in p.read_text().splitlines()]
        routes[arm]={}
        for cam in CAMS:
            rows=[x for x in entries if x['camera_name']==cam]
            if cam==CAMS[0]:seen.update(x['raw'] for x in rows)
            d=routes[arm][cam]=dict(n=len(rows),**{k:sum((x['stats'].get(k) or 0)>0 for x in rows)
                for k in ('median_target','surface_target','road_depth','static_depth_loss','hidden_geometry_only_targets')})
            assert d['surface_target']==(j['stages'][arm]['active'] if cam==CAMS[2] else 0)
    assert seen==set(i for i in range(199) if i%5!=4)
    # S1 legacy road_map contains normalized world coordinates. Independently check
    # original training target indices by projecting them into cached training cameras.
    cache=R/'cache';mp=cache/'road_map.npz'
    with np.load(mp,allow_pickle=False) as a:
        M=a['xyz'].astype(float);scale=float(a['scale'])
    mat=np.loadtxt(R/'inputs/transform_matrix.txt');assert np.allclose(np.linalg.norm(mat[:3,:3],axis=0),scale)
    source=m.H/'world_support.npz'
    with np.load(source,allow_pickle=False) as data:
        xyz,raws=data['xyz'],data['raws']
    prep,ll=logs(NAMES)
    acc=[];hidden=[];miss=total=0;dig=hashlib.sha256()
    for i in sorted(seen):
        p=cache/f'road_target_{i:03}.npz';pc=cache/f'camera_{i:03}.npz'
        dig.update((sha(p)+sha(pc)).encode())
        with np.load(p) as t,np.load(pc) as cam:
            ids=t['ids'];a=cam['w2c'];q=M[ids]@a[:3,:3].T+a[:3,3]
            pixel=np.floor((q@cam['k'].T)[:,:2]/q[:,2:])
            miss+=int((pixel!=t['xy']).any(axis=1).sum());total+=len(ids)
            acc.extend(ids);hidden.extend(ids[t['hidden']])
    assert miss<total*.001
    trees={k:cKDTree(M[np.unique(v)]/scale) for k,v in [('any',acc),('hidden',hidden)]}
    groups=[]
    for i in m.FOUR:
        u,d5,_,d15=[m.load(i,1,prep,[w]) for w in ll]
        obs,z,_,v=road.witnesses()[i,1]
        core=cv2.erode(((u['o']==4)&np.isin(u['sem'],range(13,19))&u['valid']).astype('B'),np.ones((5,5),'B'))>0
        y,x=np.where(core&obs)
        C=np.asarray(v['T_source_world_from_camera']);K=np.asarray(v['K'])
        q=(xyz-C[:3,3])@C[:3,:3];t=q[:,2]
        a,b=np.floor((q@K.T)[:,:2]/np.maximum(.1,t)[:,None]).astype(int).T
        ids=np.where((a>=0)&(a<480)&(b>=0)&(b<320)&(t>1)&(t<65)&(abs(raws-i)>=5))[0]
        ids=ids[obs[b[ids],a[ids]]&core[b[ids],a[ids]]]
        key=b[ids]*480+a[ids];order=np.lexsort((t[ids],key));unique=np.r_[True,np.diff(key[order])!=0]
        ix=ids[order[unique]]
        assert np.array_equal(t[ix],z[y,x]) and np.array_equal(a[ix],x) and np.array_equal(b[ix],y)
        # Use actual closest source xyz, not pixel-centre backprojection.
        w=(xyz[ix]@mat[:3,:3].T+mat[:3,3])/scale
        def accurate(d):
            return (d['delete_alpha'][y,x]>=.5)&(abs(d['delete_z'][y,x]-z[y,x])<=sp.tol(z[y,x]))
        g5=accurate(d5);g15=accurate(d15)
        groups.append(dict(raw=np.full(len(x),i),kept=g5&g15,lost=g5&~g15,gained=~g5&g15,never=~g5&~g15,
                           **{k:t.query(w,workers=1)[0] for k,t in trees.items()}))
    a={k:np.hstack([g[k] for g in groups]) for k in groups[0]}
    assert sum(a['lost'])==1112 and sum(a['gained'])==323 and len(a['raw'])==4434
    def evaluate(mask):
        return {g:{k:stats(a[k][mask&a[g]]) for k in trees} for g in ['lost','kept','gained','never'] if (mask&a[g]).any()}
    out=dict(routes=routes,checked=dict(frames=len(seen),legacy_projections=total,integer_pixel_discrepancies=miss,unique_map_points={k:t.n for k,t in trees.items()}),
        all=evaluate(a['raw']>=0),raw={i:evaluate(a['raw']==i) for i in m.FOUR},
        units='Euclidean world metres from closest repeated training return at each supported held-out core pixel to nearest distinct road_map location selected by a training front target, across all 160 training times. Hidden restricts to legacy targets marked hidden in at least one time. Distance is a support diagnostic, not the footprint of a loss or Gaussian.',
        pins=dict(code=sha(__file__),map=sha(mp),support=sha(source),view_transform=sha(R/'inputs/transform_matrix.txt'),ordered_targets_and_cameras=dig.hexdigest()))
    save(A/'records/front_support.json',out)
    print(routes,out['checked'],out['all'])
if __name__=='__main__':run()
