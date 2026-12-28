"""Decompose two visible a17 outlying blobs and two same-frame body patches."""
from offsets import centers
import seed_lineage as sl
from scipy.spatial import cKDTree
from contribution import state,here,r,read,sha,output,np,J,W,b
from scipy.spatial.transform import Rotation
import cv2,gc
anchors={'a17_044_F':[(95,60),(92,54),(229,135)],'a17_049_R':[(365,49),(350,43),(203,119)]}
def examine(s,sample,key,e,j):
    car,raw,view=key.split('_')
    raw=int(raw);camera=1 if view=='F' else 3
    x0,y0,x1,y1=e['xyxy']
    assert sha(e['file'])==e['sha']
    alpha=cv2.imread(e['file'],0)[:,x1-x0:]/255.
    assert alpha.shape==(y1-y0,x1-x0)
    centers=[anchors[key][j],anchors[key][2]]
    patch=np.array([(x+u,y+v) for x,y in centers for u in (-4,0,4) for v in (-4,0,4)])
    uv=patch+[x0,y0]
    a=s['dyn'][18]
    ray,p,z,tags,idx=sample(s,uv,camera,raw)
    ids=tags==18
    ray,p,idx=[v[ids] for v in (ray,p,idx)]
    w=np.zeros(len(p))
    limits=np.r_[0,np.bincount(ray,minlength=len(uv)).cumsum()]
    for l,h in zip(limits,limits[1:]):
        if h==l:continue
        tt=np.cumprod(1-p[l:h]);n=int((tt>=1.e-4).sum())
        if n:w[l:l+n]=np.r_[1.,tt[:n-1]]*p[l:l+n]
    reconstructed=np.bincount(ray,weights=w,minlength=len(patch))
    observed=alpha[patch[:,1],patch[:,0]]
    err=abs(observed-reconstructed).max()
    assert err<.003,(key,err,observed,reconstructed)
    R=Rotation.from_quat(a['q'][:,[1,2,3,0]]).as_matrix()
    cfg=s['cfg']
    extent=cfg['ablation_support_sigma']*np.sqrt(((R*a['sd'][:,None,:])**2).sum(2))
    half=s['bank']['half_dims'][s['ids'].index(18)]/r.fac
    allowed=half+cfg['editable_init_box_margin_m']
    slack=allowed-extent-abs(a['x']/r.fac)
    assert slack.min()>-1e-4,slack.min()
    result=dict(centers=centers,alpha_max_error=err,half_m=half.tolist(),support_sigma=cfg['ablation_support_sigma'])
    for i,label in enumerate(['blob','body']):
        m=(ray//9==i)&(w>0)
        by_id=np.bincount(idx[m],w[m],minlength=len(a['x']))
        use=np.flatnonzero(by_id>0);w1=by_id[use]
        k=use[w1.argmax()]
        def mean(x):return np.average(x[use],weights=w1,axis=0).tolist()
        def touch(tol):return [mean((slack<tol).sum(1)>=d) for d in (1,2,3)]
        result[label]=dict(alpha=float(observed[i*9:(i+1)*9].mean()),terms=len(w1),top_share=float(w1.max()/w1.sum()),
            top5_share=float(np.sort(w1)[-5:].sum()/w1.sum()),mean_local_m=mean(a['x']/r.fac),mean_opacity=mean(a['op']),
            mean_max_sigma_cm=mean(a['size']*100),gap_m=mean(slack),within_1mm=touch(.001),within_1cm=touch(.01),
            within_5cm=touch(.05),top_index_after_culling=int(k))
        groups=result[label]
        groups.update(nearest_seed_m=mean(nearest),over20cm_mass=mean(nearest>.2),
            above_confidence_mass=mean(conf>=.55),mean_confidence=mean(conf),split_line_mass=mean(marked),
            initial_sigma_m=mean(initial_sd),original_mass=mean(original),source_dist_m=mean(travel),
            mean_initial_center_m=mean(xyz[lines]))
    return result
out=dict(source=sha(__file__),description='Exploratory crop coordinates picked visually in 960px camera. Each 3x3 grid sampled at 4px spacing. Native poses and same activation threshold. Per-point isolated T alpha. Distances to the actual support constraint after subtracting orientation-dependent extent. Each triplet is mass within tolerance of >=1, >=2 and 3 box faces. Nearest to any same-car seed after motion alignment, source distance to own seed. Initial sigma is a counterfactual local KNN. No independent surface truth. No changes to the scene.')
t0,stamp,xyz,scale=centers()
assert abs(r.fac-scale)<1.e-9
tree=cKDTree(xyz[t0==18])
dist,_=sl.knn(xyz[t0==18]*scale,scale)
for j,name in enumerate(['A','P05']):
    s,sample=state(J/'coord/eval/Z05' if not j else W/here.name/'score/P05',5000)
    v=read(here/f'screen_{name}.json')
    assert v['checkpoint']==s['info']['checkpoint']
    base=read(here/('seed_P05.json' if j else 'seed_lineage.json'))
    z,sha1,rec=sl.load_state(sl.Path(base['checkpoint']).parents[1]/'formal_SH/complete_005000.pt')
    assert sha1==v['checkpoint']
    dyn=z['dynamic']
    op=r.expit(dyn[6].detach().numpy().ravel())
    active=(dyn[18].numpy().ravel()==18)&(op>=1/255)
    assert np.array_equal(op[active],s['dyn'][18]['op'])
    lines=dyn[14]['sgcm_lineage_v1']['lineage_ids'].numpy().ravel()[active]
    assert (t0[lines]==18).all()
    initial_sd=dist[np.searchsorted(np.flatnonzero(t0==18),lines)]
    conf=z['local']['dynamic']['confidence'].numpy()[active]
    original=z['local']['dynamic']['birth'].numpy()[active]==0
    marked=dyn[7].detach().numpy().ravel()[active]!=stamp[lines]
    centers_now=s['dyn'][18]['x']/scale
    nearest=tree.query(centers_now,k=1)[0]
    travel=np.linalg.norm(centers_now-xyz[lines],axis=1)
    del z,dyn
    gc.collect()
    out[name]={}
    for key in anchors:
        a=examine(s,sample,key,v['examples'][key],j);out[name][key]=a
        for what in ['blob','body']:
            x=a[what]
            print(name,key,what,x['terms'],round(x['alpha'],4),round(x['top5_share'],3),np.round([x[k] for k in ('nearest_seed_m','over20cm_mass','mean_confidence','above_confidence_mass','original_mass','split_line_mass','source_dist_m')],3))
    del s,sample;gc.collect()
output(here/'blob_origin.json',out)
