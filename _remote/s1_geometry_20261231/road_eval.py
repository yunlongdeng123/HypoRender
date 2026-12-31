"""Physical TOP first returns on the existing edit grid. No rendered input to selection."""
import os,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from build_runtime import J,PRIOR,M,read,sha,save,put,CAMS,R
import numpy as np,cv2
cv2.setNumThreads(1)
ROOT=J/'road_eval'
OLD=PRIOR/'edits/S10/manifest.json'
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
def keys():
    entries={}
    for r in read(OLD)['rows']:
        entries.setdefault((r['raw'],r['camera']),r['actor'])
    assert len(entries)==186
    return entries
def reference():
    sys.path[:0]=[str(HERE.parent/d) for d in ['s1_unified_20261223','scene065_consistency_20261221']]
    import clock_check as cc, capture as cap, geometry as g
    views={(r['raw'],r['camera']):r for r in read(R/'views.json')}
    records=keys()
    files={}
    rawset=set(i for i,c in records)
    for i,f in cc.records(*cc.SOURCES['065']):
        if i not in rawset:continue
        xyz,cp,_,_=g.returns(f,False)
        for j,camera in enumerate(CAMS):
            row=views[i,camera]
            cam,=[c for c in f.context.camera_calibrations if c.name==j+1]
            im,=[c for c in f.images if c.name==j+1]
            cal=cap.calibration(cam,im,480,320)
            assert cal['direction']==4
            ix,slot=np.where(cp[:,:,0]==j+1)
            u,v=cp[ix,slot,1:].astype('d').T
            dt=cap.readout(cal,u,v)
            T=cal['c2w']
            loc=(xyz[ix]-T[:3,3])@T[:3,:3]
            X,Y,z=cap.optical(cal,*loc.T,dt)
            assert np.isfinite(z).all()
            uv=cv2.undistortPoints(np.c_[u,v][:,None],cal['native'],cal['dist'],P=np.array(row['K']))[:,0]
            x,y=np.rint(uv).astype(int).T
            zmin=np.full((320,480),1e4,'f')
            ok=(x>=0)&(x<480)&(y>=0)&(y<320)&(z>0.)
            np.minimum.at(zmin,(y[ok],x[ok]),z[ok])
            assert all(sha(row[k])==row['input_sha256'][k] for k in ('valid','semantic'))
            valid=cv2.imread(row['valid'],0)>0
            sem=np.load(row['semantic'],allow_pickle=False)
            with np.load(M/f'{i:03}_{j}.npz',allow_pickle=False) as d:lab=d['physical']
            assert sem.shape==lab.shape==zmin.shape
            domain=valid & ((lab==0)|(lab==255)) & (sem==0)
            road=cv2.erode(domain.astype('B'),np.ones((5,5),'B'),borderType=0,borderValue=0)>0
            p=np.flatnonzero(road & (zmin>1.) & (zmin<=60.))
            data=np.zeros(len(p),dtype=[('pixel','<i4'),('metres','<f4'),('unassigned','?')])
            data['pixel']=p;data['metres']=zmin.ravel()[p];data['unassigned']=lab.ravel()[p]==255
            name=f'{i:03}_{camera}.bin'
            put(ROOT/name,data.tobytes())
            files[name]=dict(h=sha(ROOT/name),n=len(p),unknown=int(data['unassigned'].sum()))
        if i%10==0:print(i,len(files),flush=True)
    assert len(files)==len(records)
    save(ROOT/'index.json',dict(files=files,source=cc.SOURCES['065'][-1],plan=sha(OLD),masks=sha(M/'manifest.json')))
    print('road',len(files),sum(v['n'] for v in files.values()),sum(v['unknown'] for v in files.values()))
def evaluate():
    from collections import defaultdict
    refs=read(ROOT/'index.json')
    assert refs['masks']==sha(M/'manifest.json') and refs['plan']==sha(OLD)
    models=['S10','G10']
    stores={}
    for tag in models:
        d=read(J/'editgeo'/tag/'manifest.json')
        b=(PRIOR if tag=='S10' else J)
        assert d['checkpoint']==read(b/'STOP_AT_10000.json')['checkpoint']
        stores[tag]={(r['actor'],r['raw'],r['camera']):r['ops']['identity']['bin'] for r in d['rows']}
    groups=defaultdict(list)
    for (i,cam),act in keys().items():
        name=f'{i:03}_{cam}'
        f=ROOT/(name+'.bin')
        row=refs['files'][f.name]
        assert row['h']==sha(f)
        a=np.fromfile(f,dtype=[('pixel','<i4'),('metres','<f4'),('unassigned','?')])
        assert len(a)==row['n']
        buf=[]
        for tag in models:
            p=J/'editgeo'/tag/act/name/'identity.bin'
            assert sha(p)==stores[tag][act,i,cam]
            _,mass,alpha,z=np.fromfile(p,dtype='<f2').reshape(4,-1)[:,a['pixel']].astype('f')
            assert np.isfinite(z).all() and np.isfinite(mass).all()
            buf+=[mass,alpha,np.abs(z-a['metres'])]
        mat=np.stack(buf,axis=1)
        groups['all'].append(mat)
        groups[cam].append(mat)
        groups['unknown'].append(mat[a['unassigned']])
        groups['static'].append(mat[~a['unassigned']])
    result={}
    for grp,rows in groups.items():
        data=np.concatenate(rows)
        paired=(data[:,0]>=.5)&(data[:,3]>=.5)
        r=result[grp]=dict(hits=len(data),both_covered=int(paired.sum()))
        for j,tag in enumerate(models):
            mass,alpha,error=data[:,3*j:3*j+3].T
            hit=mass>=.5
            def pct(x):return float(100*np.mean(x))
            r[tag]=dict(covered_pct=pct(hit),large_hole_pct=pct(alpha<.5),mean_static=float(mass.mean()),
                    within_25cm_pct=pct(hit&(error<=.25)),within_50cm_pct=pct(hit&(error<=.5)),
                    within_1m_pct=pct(hit&(error<=1.)),paired_p50_m=float(np.median(error[paired])),
                    paired_p90_m=float(np.percentile(error[paired],90)),paired_mae_m=float(error[paired].mean()))
    doc=dict(views=len(keys()),groups=result,source=sha(ROOT/'index.json'),method=sha(__file__),
        renders={m:sha(J/'editgeo'/m/'manifest.json') for m in models})
    if '--verify' in sys.argv:assert doc==read(HERE/'road_result.json')
    else:save(HERE/'road_result.json',doc)
    print(result['all'])
if __name__=='__main__':
    if '--reference' in sys.argv:reference()
    else:evaluate()
