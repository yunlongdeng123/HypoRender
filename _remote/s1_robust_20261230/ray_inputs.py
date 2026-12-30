"""Reconstruct sparse ray inputs from TOP measurements. No model-generated inputs."""
import sys,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cross_view import a,M,Q,HERE,e,np,cv2
sys.path.insert(0,str(HERE.parent/'s1_unified_20261223'))
import clock_check as cc,capture as cap,geometry as g
def run():
    assert e.sha(Q/'cross_view_raw.json')==e.read(HERE/'cross_view.json')['raw_sha256']
    selected=e.read(Q/'cross_view_raw.json')['rows']
    idx=e.read(M/'index.json')
    assert e.sha(M/'index.json')==e.read(HERE/'cross_view.json')['beams']
    records=[];poses=[];data=[];n=0;frames=0
    keys={r['raw'] for r in selected if r['actor'] in ['a3','a7']}
    for i,f in cc.records(*cc.SOURCES['065']):
        frames+=1
        if i not in keys:continue
        pth=M/f'{i:03}.npz'
        assert e.sha(pth)==idx['rows'][i]['sha256']
        xyz,cp,ids,t=g.returns(f,False)
        ids_to_j={k:j for j,k in enumerate(ids)}
        assert len(ids_to_j)==len(ids)
        with np.load(pth) as z:p=z['FR']
        for r in selected:
            if r['raw']!=i or r['actor'] not in ['a3','a7']:continue
            assert r['pair']=='FR'
            tag=1+int(r['actor'][1:])
            b=p[(p[:,4]==tag)&a.valid(p[:,:2])&a.valid(p[:,2:4])]
            assert len(b)==r['beams']
            target,=[o for o in f.laser_labels if g.owners.get(o.id)==tag]
            v=np.hypot(target.metadata.speed_x,target.metadata.speed_y)
            js=[ids_to_j[int(j)] for j in b[:,6]]
            for cid in (1,3):
                c,=[j for j in f.context.camera_calibrations if j.name==cid]
                im,=[j for j in f.images if j.name==cid]
                cal=cap.calibration(c,im,960,640)
                assert cal['direction']==4 and c.width==1920
                T=cal['c2w'];K=cal['native']
                site=cp[js]
                k,slot=np.where(site[:,:,0]==cid)
                np.testing.assert_array_equal(k,np.arange(len(js)))
                observed=site[k,slot,1:].astype('d')
                uv=cv2.undistortPoints(observed[:,None],K,cal['dist'],P=np.diag([.5,.5,1.])@K)[:,0]
                local=(xyz[js]-T[:3,3])@T[:3,:3]
                assert np.all(local[:,2]>1)
                vec=np.r_[cal['vel'],cal['omega'],K[0,0],K[1,1],K[0,2],K[1,2],cal['dist'],cal['wait'],cal['duration'],c.width]
                poses.append(vec)
                data.append(np.c_[local,uv,np.full(len(k),len(poses)-1)])
                records.append([i,tag,cid,n,n+len(k),float(v)])
                n+=len(k)
        if i%40==0:print(i,n,flush=True)
    assert len(records)==232 and frames==199
    np.savez(Q/'ray_inputs.npz',records=np.array(records),inputs=np.concatenate(data),params=np.array(poses))
    print('rays',n,'speed max',max(u[-1] for u in records),flush=True)
if __name__=='__main__':run()
