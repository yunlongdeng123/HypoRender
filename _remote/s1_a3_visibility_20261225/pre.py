"""Prepare immutable camera, world-state and LiDAR inputs before seeing the experiment."""
from anchor import *
import io,numpy as np,gzip,cv2
sys.path[:0]=[str(HERE.parent/'s1_side_audit_20261225'),str(HERE.parent/'scene065_edit_20261213')]
import sampling as s
import scene as sc
g=s.g
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
def states(fr):
    rev={v:k for k,v in g.candidates['aliases'].items()}
    T=np.array(fr['ego'])
    T[:3,3]+=fr['map_offset']+T[:3,:3]@np.array([1.458,0,.9])
    roster={'ego':dict(pose=T.tolist(),dims=[5.224,2.05,1.8])}
    for b in fr['boxes']:
        a=rev.get(b['track_id'],b['track_id'])
        assert a not in roster
        roster[a]=dict(pose=sc.pose(*(np.array(b['xyz'])+fr['map_offset']),b['yaw']).tolist(),dims=b['dimensions'])
    removed={k:v for k,v in roster.items() if k!='a3'}
    probe=dict(pose=roster['a3']['pose'],dims=[.1]*3)
    def query(r):
        overlap={k:sc.overlap(v,r['ego']) for k,v in r.items() if k!='ego'}
        return dict(n=len(r),roster=digest(r),centre=[k for k,v in r.items() if sc.overlap(probe,v)>=0],
            ego_hits=sorted(k for k,w in overlap.items() if w>=0),ego_axes=overlap)
    a,b=query(roster),query(removed)
    assert a['centre']==['a3'] and not b['centre']
    gap=-a['ego_axes'].pop('a3')
    assert a.pop('ego_axes')==b.pop('ego_axes') and a['n']==b['n']+1
    return dict(keep=a,delete=b,ego_a3_axis_gap_m=gap,pose=roster['a3']['pose'],dims=roster['a3']['dims'],others_equal=True,
                actor='a3',tag=g.owners[g.candidates['aliases']['a3']])
def main():
    pin()
    assert g.aliases[4]=='a3' and sc.NAMES['a3']==4 and g.CAM==CAM
    tr=W/'hugsim_alignment_20261206/data/physics/map_tracks.json.gz'
    assert sha(tr)=='e211065e3cadec9fe153558391f30ac2641a534ad7fb8a9d255c8f57f0e8a04a'
    fs=json.loads(gzip.decompress(tr.read_bytes()))['frames']
    todo=set(pairs('probe')+pairs('clip'))
    info=dict(boot=boot(),inputs={str(p):sha(p) for p in [tr,Path(s.__file__),Path(g.__file__),Path(sc.__file__),g.D/'motion/index.json',HERE/'pre.py',HERE/'anchor.py']},
            tag=4,checkpoint=PIN,build=BUILD,frames={},views={})
    for i,f in s.op.records(*s.op.SOURCES['065']):
        if i not in {r for r,_ in todo}:continue
        assert fs[i]['timestamp_us']==f.timestamp_micros
        info['frames'][i]=states(fs[i])
        xyz,cp,beams,t=g.returns(f,False)
        owner,vel=g.moving(f,xyz)
        a=np.load(io.BytesIO(g.check(g.D/'motion'/f'{i:03}.npz',s.oldclaims[i]['sha256'])))['FR']
        a=a[a[:,4]==4]
        if i in FOUR:assert len(a)==[88,458,324,99][FOUR.index(i)]
        if i in CLIP:assert len(a)>=256
        for c in f.context.camera_calibrations:
            k=c.name
            if (i,k) not in todo:continue
            key=f'{i:03}_{k}';v=g.V[i,CAM[k]]
            u,x,y,z,can=s.pre_mask(i,f,c,xyz,cp,t,vel)
            order=np.argsort(beams[u])
            j=order[np.searchsorted(beams[u][order],a[:,6].astype(int))] if k!=2 else np.empty(0,int)
            if k!=2:
                assert np.array_equal(beams[u][j],a[:,6]) and (owner[u[j]]==4).all()
                np.testing.assert_allclose(can[j],a[:,:2] if k==1 else a[:,2:4],atol=.00005,rtol=0)
            common=np.c_[x[j],y[j],z[j],beams[u[j]]]
            pixel=y*480+x
            idx=np.lexsort((z,pixel))
            idx=idx[np.r_[True,np.diff(pixel[idx])!=0]]
            rays=np.c_[x[idx],y[idx],z[idx],owner[u[idx]],beams[u[idx]]]
            valid=g.support(v,'valid')>0
            o=g.support(v,'instance')
            sem=g.support(v,'semantic')
            dep=np.load(io.BytesIO(g.check(v['depth'],v['input_sha256']['depth'])))['depth']
            road=valid&(sem==0)
            inner=cv2.erode(road.astype('B'),np.ones((11,11),'B'),borderValue=0,borderType=0)>0
            k5=np.ones((5,5),'B')
            vehicle=np.zeros_like(o,'B')
            dyn=owner[u]!=0
            vehicle[y[dyn],x[dyn]]=1
            safe=inner&(cv2.dilate(vehicle,k5)==0)
            added=safe&(o==4)&(cv2.dilate(((dep>.5)&(dep<80)&road).astype('B'),k5)>0)
            fn=H/'pre'/(key+'.npz')
            np.savez_compressed(fn,gt=s.rgb(v)[:,:,::-1],valid=valid,sem=sem,o=o,common=common,rays=rays,safe=safe,added=added)
            info['views'][key]=dict(raw=i,k=k,camera=CAM[k],held=i%5==4,time=v['model_timestamp'],timestamp_s=v['timestamp_s'],
                 world=info['frames'][i]['delete']['roster'],image=v['sha256'],sha=sha(fn),n=len(common),rays=len(rays),added=int(added.sum()))
        print(i,len(a),info['frames'][i]['keep']['n'],flush=True)
    assert len(info['views'])==len(todo)
    assert sum(info['views'][f'{i:03}_3']['added'] for i in LATE)==80544
    save(REC/'pre.json',info)
if __name__=='__main__':main()
