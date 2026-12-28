"""Inspect every endpoint which casts a column veto in Z05. CPU training observations only.
Run after audit.py with the same Python environment.
"""
from audit import *
def probe():
    prior=read(HOME/'summary.json')
    assert sha(HOME/'audit.py')==prior['source']
    rec=prior['methods']['Z05']
    a=candidates('Z05')
    assert a.stats['uid_hash']==rec['uid_hash']
    target=np.isin(a.uid,[q['uid'] for q in rec['external_diagnostic']['details']])
    assert target.sum()==10
    rows=views(R1)
    with np.load(R1/'cache/road_map.npz') as f:
        road=world(f['xyz']);tree=cKDTree(road[:,:2])
    tags=['column','label','expanded','road','pole','road_sem','unexplained','high','low','same_height']
    n=len(a.uid)
    total=np.zeros((n,len(tags)),int)
    voted=np.zeros_like(total)
    centre=a.center
    near=np.full(n,np.inf)
    closest={}
    for i,frame in frames():
        path=L/'top'/f'{i:03}.npz'
        assert sha(path)==next(t['sha'] for t in X['frames'] if t['raw']==i)
        with np.load(path) as f:
            u=f['unit'].astype(float);u/=np.linalg.norm(u,axis=1,keepdims=True)
            o=f['origin'].astype(float)
            live=[o[r>0]+r[r>0,None]*u[r>0] for r in [f['r'],f['r2']]]
            ego=f['ego'];boxes=f['boxes']
        periph,counts=peripheral(frame)
        points=np.concatenate([*live,periph])
        kind=np.repeat(np.arange(10),[len(live[0]),len(live[1]),*counts[1:].ravel().tolist()])
        assert len(points)==len(kind)
        delta=anchor+[0,0,dz[i]]
        pos=centre-delta
        # Every point eligible for a sphere/direct veto or a column falls in this conservative box.
        margin=np.maximum(2.,(.12+2*a.sig.max())*np.array([1.,1.,3.]))
        use=np.all((points>=pos.min(0)-margin)&(points<=pos.max(0)+margin),axis=1)
        points=points[use];kind=kind[use]
        if not len(points):continue
        nearest,j=cKDTree(points).query(pos)
        take=(nearest<near)&(nearest<.15)
        near=np.minimum(near,nearest)
        hits=cKDTree(points/[1.,1.,3.]).query_ball_point(pos/[1.,1.,3.],r=.12+2*a.sig)
        selected=np.unique(np.concatenate([np.array(v,int) for v in hits]+[j[take]]))
        if not len(selected):continue
        pts=points[selected];pts_world=pts+delta
        veh=(pts-ego[:3,3])@ego[:3,:3]
        label=np.zeros(len(pts),bool);expanded=label.copy()
        for x,y,z,yaw,l,w,h,speed in boxes:
            co=np.cos(yaw);si=np.sin(yaw)
            loc=(veh-[x,y,z])@np.array([[co,-si,0],[si,co,0],[0,0,1.]])
            dist=abs(loc)-np.array([l,w,h])*.5
            label|=np.all(dist<=0,axis=1)
            expanded|=np.all(dist<=np.array([.35+.1*speed,.35+.1*speed,.25]),axis=1)
        dr,ir=tree.query(pts_world[:,:2],k=5)
        rr=(dr[:,0]<=.25)&(abs(np.median(road[ir,2],1)-pts_world[:,2])<=.15)
        pole=np.zeros(len(pts),bool);rd=pole.copy()
        for c in cams:
            row=rows[i,c]
            P=np.array(row['T_source_world_from_camera'])
            s=(pts_world-P[:3,3])@P[:3,:3]@np.array(row['K']).T
            x,y=np.floor(s[:,:2]/np.maximum(1e-6,s[:,2:])+.5).astype(int).T
            valid=(s[:,2]>.2)&(x>=0)&(x<480)&(y>=0)&(y<320)
            if valid.any():
                assert sha(row['semantic'])==row['input_sha256']['semantic']
                sem=np.load(row['semantic'])[y[valid],x[valid]]
                pole[valid]|=np.isin(sem,[5,6,7])
                rd[valid]|=sem==0
        facts=np.stack([np.ones(len(rr),bool),label,expanded,rr,pole,rd,~(expanded|rr|pole|rd)],axis=1)
        for idx,v in enumerate(hits):
            if len(v):
                sel=np.searchsorted(selected,v)
                diff=pts[sel,2]-pos[idx,2]
                cur=np.r_[facts[sel].sum(0),(diff>.3).sum(),(diff<-.3).sum(),(abs(diff)<=.3).sum()]
                total[idx]+=cur
                voted[idx]+=cur>0
            if take[idx]:
                ix=np.searchsorted(selected,j[idx])
                closest[idx]=dict(uid=int(a.uid[idx]),raw=i,laser=int(kind[j[idx]]//2+1),echo=int(kind[j[idx]]%2+1),
                    distance=float(nearest[idx]),sensor_xyz=veh[ix].tolist(),surface_z_diff_m=float(pts[ix,2]-pos[idx,2]),
                    **dict(zip(tags[1:7],facts[ix,1:7].tolist())))
    assert pct(near)==rec['quantiles']['nearest']
    assert (total[:,0]>0).sum()==rec['aggregate']['column']
    def describe(m):
        v=voted[m];t=total[m]
        return dict(n=int(m.sum()),centres=dict(zip(tags,((v>0).sum(0)).tolist())),votes=dict(zip(tags,v.sum(0).tolist())),
            returns=dict(zip(tags,t.sum(0).tolist())),expanded_and_all_column=bool(np.array_equal(t[:,0],t[:,2])))
    out=dict(source=sha(__file__),prior=sha(HOME/'summary.json'),all_z05=describe(np.ones(n,bool)),focus=describe(target),
        details=[dict(uid=int(a.uid[j]),votes=dict(zip(tags,voted[j].tolist())),nearest=float(near[j])) for j in np.flatnonzero(target)],
        direct=list(closest.values()),notes=['Counts are centre-return pairs, not unique beams. A target label is joined only after scanning all Z05 candidates.',
        'Label means inside an actual measured 3D object box, expanded uses the prior TOP margins. Road is within 25cm XY of a road-map point and within 15cm of the five-neighbour median height. Semantics are projection hints without visibility filtering. High or low are more than 30cm above/below a candidate.'])
    p=HOME/'support.json'
    data=json.dumps(out,indent=1,allow_nan=False)+'\n'
    if p.exists():assert p.read_text()==data
    else:p.write_text(data)
    print('PASS',out['focus'],out['direct'],sha(p))
if __name__=='__main__':probe()
