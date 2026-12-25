"""Side views only. Re-use training road masks and deduplicate direct visible TOP returns."""
from pathlib import Path
import sys,numpy as np
A=Path(__file__).resolve().parent
sys.path.insert(0,str(A.parent/'s1_side_audit_20261225'))
import sampling as s
g=s.g
D=s.W/A.name
def run():
    source=A.parent/'s1_side_audit_20261225/records/road.json'
    assert s.sha(source)=='3bee64d96d9bea80b0a2ae3e5acff6d2fba75964363cb73ab95b5b9d77b50ddb'
    mask=s.read(source)
    actor_ids=s.actors
    assert actor_ids[2]==4
    folder=D/'visible_rays'
    folder.mkdir(exist_ok=True)
    counts=np.zeros((2,len(actor_ids)),int)
    entries={}
    for i,f in s.op.records(*s.op.SOURCES['065']):
        if i%5==4:continue
        xyz,cp,beams,t=g.returns(f,False)
        owner,vel=g.moving(f,xyz)
        for c in f.context.camera_calibrations:
            k=c.name
            if k not in (2,3):continue
            v=g.V[i,g.CAM[k]]
            key=f'{i:03}_{g.CAM[k]}.npy'
            path=Path(mask['folder'])/key
            assert s.sha(path)==mask['masks'][key]
            road=np.unpackbits(np.load(path)).reshape(320,480).astype(bool)
            if road.any():
                idx,x,y,z,can=s.pre_mask(i,f,c,xyz,cp,t,vel)
                pix=y*480+x
                order=np.lexsort((z,pix))
                use=order[np.r_[True,np.diff(pix[order])!=0]]
                use=use[road[y[use],x[use]]&(owner[idx[use]]==0)]
                lab=g.support(v,'instance')[y[use],x[use]]
                assert np.isin(lab,actor_ids).all()
                assert (g.support(v,'semantic')[y[use],x[use]]==0).all()
                which=np.array([actor_ids.index(q) for q in lab],int)
                counts[k-2]+=np.bincount(which,minlength=len(actor_ids))
                a=np.c_[pix[use],which,z[use]].astype('f')
            else:a=np.empty((0,3),'f')
            path=folder/key
            np.save(path,a)
            entries[key]=dict(raw=i,k=k,n=len(a),sha=s.sha(path))
        if i%20==0:print(i,counts.sum(),flush=True)
    assert set(entries)==set(mask['masks']) and len(entries)==320
    out=dict(actors=actor_ids,rows=entries,folder=str(folder),counts=counts.tolist(),
        mask_pin=s.sha(source),source=s.sha(Path(__file__)),sha_geometry=s.sha(Path(g.__file__)),top_first_only=True,
        train_only=True,negatives=int(counts.sum()),margin_m=.15,margin_relative=.025)
    s.save(A/'records/rays.json',out)
    print(counts,s.sha(A/'records/rays.json'))
if __name__=='__main__':run()
