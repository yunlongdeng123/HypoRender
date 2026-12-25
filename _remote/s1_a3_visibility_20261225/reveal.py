"""Static background support at disocclusions, diagnostic only. Never use original car RGB as a target."""
from measure import *
sys.path.insert(0,str(HERE.parent/'s1_side_audit_20261225'))
import sampling as s
g=s.g
def gather():
    # Measured training returns only. Use native ray reprojection for a single exposure pose,
    # consistent with the actual renderer. Separate timestamps needed for a confirmation.
    xyzs=[];raws=[]
    for i,f in s.op.records(*s.op.SOURCES['065']):
        if i%5==4:continue
        xyz,cp,beam,t=g.returns(f,False)
        owner,vel=g.moving(f,xyz)
        ok=np.zeros(len(xyz),bool)
        for c in f.context.camera_calibrations:
            if c.name not in (1,3):continue
            idx,x,y,z,_=s.pre_mask(i,f,c,xyz,cp,t,vel)
            v=g.V[i,CAM[c.name]]
            road=(g.support(v,'semantic')==0)&(g.support(v,'valid')>0)
            road=cv2.erode(road.astype('B'),np.ones((7,7),'B'),borderValue=0,borderType=0)>0
            ok[idx[road[y,x]]]=True
        q=xyz[ok&(owner==0)]
        xyzs.append(q);raws.append(np.full(len(q),i,dtype=np.int16))
    np.savez(H/'world_support.npz',xyz=np.concatenate(xyzs),raws=np.concatenate(raws))
def main():
    path=H/'world_support.npz'
    if not path.exists():gather()
    src=np.load(path)
    xyz=src['xyz'];raws=src['raws']
    assert len(np.unique(raws))==160 and (raws%5!=4).all()
    rows=[];prep=read(REC/'pre.json')
    logs=[read(REC/'p01.json')]
    for i,k in pairs('probe'):
        if k==2:continue
        d=load(i,k,prep,logs)
        v=g.V[i,CAM[k]]
        C=np.array(v['T_source_world_from_camera']);K=np.array(v['K'])
        q=(xyz-C[:3,3])@C[:3,:3]
        z=q[:,2]
        xy=np.floor((q@K.T)[:,:2]/np.maximum(.1,z)[:,None]).astype(int)
        x,y=xy.T
        ids=np.where((x>=0)&(y>=0)&(x<480)&(y<320)&(z>1)&(z<65)&(abs(raws-i)>=5))[0]
        # At most one (nearest) depth per raw per pixel. Test a second distinct raw.
        key=y[ids]*480+x[ids]
        order=np.lexsort((z[ids],raws[ids],key));key=key[order];idx=ids[order]
        unique=np.r_[True,(np.diff(key)!=0)|(np.diff(raws[idx])!=0)]
        key=key[unique];idx=idx[unique]
        near=np.full((320*480,),1e5)
        np.minimum.at(near,key,z[idx])
        good=z[idx]<=near[key]+.15+.025*near[key]
        count=np.bincount(key[good],minlength=len(near))
        low=np.full(len(near),199);high=np.zeros(len(near))
        np.minimum.at(low,key[good],raws[idx[good]]);np.maximum.at(high,key[good],raws[idx[good]])
        support=((count>=2)&(high-low>=5)).reshape(320,480)
        z0=near.reshape(320,480)
        core=cv2.erode(((d['o']==4)&np.isin(d['sem'],range(13,19))&d['valid']).astype('B'),np.ones((5,5),'B'))>0
        measured=core&support&(d['a3']>=.5)&(z0>d['a3z']+.15+.025*d['a3z'])
        # Identify possible foreground alternatives separately. No assertion that the far road must be visible.
        def score(sel):
            dz=d['delete_z'][sel]-z0[sel];tol=.15+.025*z0[sel]
            return dict(n=int(sel.sum()),low=int((d['delete_alpha'][sel]<.5).sum()),
                weak=int((d['delete_alpha'][sel]<.1).sum()),dynamic=int((d['delete_vehicles'][sel]>=.1).sum()),
                supported=int(((d['delete_alpha'][sel]>=.5)&(abs(dz)<=tol)).sum()))
        # Control in nearby measured road with no edited foreground.
        baseline=support&d['safe']&(d['o']==0)&(d['a3']<.01)
        rows.append(dict(raw=i,k=k,core=int(core.sum()),reveal=score(measured),control=score(baseline)))
        print(rows[-1],flush=True)
    save(REC/'reveal.json',dict(source=sha(path),train_raws=160,count=len(xyz),rows=rows))
if __name__=='__main__':main()
