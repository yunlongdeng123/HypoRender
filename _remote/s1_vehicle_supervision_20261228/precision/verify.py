"""Read-only check of the fixed 1-to-1 maps and attribution of changes in natural winner arbitration."""
from reproject import *
summary=g.read(here/'summary.json')
assert summary['source_sha256']==sha(here/'reproject.py')
assert summary['side']==sha(side/'manifest.json')
assert len(summary['files'])==320 and set(summary['files'])==set(manifest['files'])
assert {f.name for f in cache.glob('*.npz')}==set(manifest['files'])
hist=Counter()
shifts=Counter()
edge=Counter()
split=Counter()
names=defaultdict(Counter)
count=0
for key,h in summary['files'].items():
    assert h==sha(cache/key) and manifest['files'][key]==sha(p.OUT/key)
    with np.load(cache/key,allow_pickle=False) as fine,np.load(p.OUT/key,allow_pickle=False) as orig:
        pix=fine['pix'];hi=fine['hi']
        assert np.array_equal(pix,orig['pix'])
        assert pix.ndim==1 and pix.shape==hi.shape and pix.dtype==hi.dtype==np.int64
        y,x=np.divmod(hi,960)
        assert np.array_equal((y//2)*480+x//2,pix)
        assert np.unique(hi).size==hi.size and ((y>=0)&(y<640)).all()
        count+=len(hi)
        hist.update(map(int,(y%2)*2+x%2))
assert count==summary['metrics']['both']['counts']['low']
changed={(i,c):(n,m,add,lost,b0,b1) for i,c,n,m,add,lost,b0,b1 in summary['records'] if add or lost or b0 or b1}
with a.path.open('rb') as f:
    for (raw,name),(n,m,add,lost,b0,b1) in changed.items():
        assert raw in train
        crc=a.meta['frames'][raw]['CRC32C']
        f.seek(crc['header_offset']+12)
        frame=g.pb.Frame.FromString(f.read(crc['payload_length']))
        xyz,cp,beam,t=g.returns(frame,False)
        owner,vel=g.moving(frame,xyz)
        c=next(c for c in frame.context.camera_calibrations if g.CAM.get(c.name)==name)
        ix,uv,z,err=p.project(raw,frame,c,xyz,cp,t,vel)
        ids=owner[ix]
        view=views[raw,name]
        ref=g.V[raw,name]
        K=np.asarray(view['K'])
        valid=g.support(ref,'valid')>0
        sem=g.support(ref,'semantic')
        instance=g.support(ref,'instance')
        vehicle=valid&np.isin(instance,actors)&np.isin(sem,np.arange(13,19))
        label=np.where(vehicle,instance,0).astype('B')
        core=vehicle&(cv2.erode(label,kernel,borderType=cv2.BORDER_CONSTANT,borderValue=0)==label)&(cv2.dilate(label,kernel)==label)
        dep=np.load(io.BytesIO(g.check(view['depth'],ref['input_sha256']['depth'])))['depth']
        near=cv2.erode(np.where(dep>0,dep,np.float32(1.e4)),kernel)
        r0,q0,v0,c0=coarse(uv,.5,z,ids,label,core,near,err)
        r1,q1,v1,c1=coarse(uv,0.,z,ids,label,core,near,err)
        h0,_=winners(uv*2,z,ids,.5)
        h1,q2=winners(uv*2,z,ids,0.)
        ok=v0&v1
        i=np.flatnonzero(ok)
        prior=dep[q1[i,1],q1[i,0]]
        ok[i]&=(prior==0)|(prior>z[i]+.15+.025*z[i])
        coarse_hit=r0&r1&ok
        fine_hit=h0&h1&ok
        pure=fine_hit&~coarse_hit
        assert not (coarse_hit&~fine_hit).any()
        for j in np.flatnonzero(pure):
            reason='both' if not (r0[j] or r1[j]) else ('sensor' if r1[j] else 'raster')
            names[g.aliases[int(ids[j])]][reason]+=1
            split[reason]+=1
        u=p.replay(K,uv,z)
        v=recheck(K,2*uv,z)
        base=coarse_hit&(np.floor(u+.5)==q1).all(1)
        final=fine_hit&(np.floor(v+.5)==q2).all(1)
        assert int(base.sum())==n and int(final.sum())==m
        assert int((final&~base).sum())==add and int((base&~final).sum())==lost
        for j in np.flatnonzero(base&~final):edge[f'{raw:03}_{name}_{g.aliases[int(ids[j])]}']+=1
assert sum(edge.values())==summary['fixed_high_float_boundary']
assert sum(split.values())==summary['metrics']['both']['counts']['raw_added']
result=dict(file=sha(Path(__file__)),summary=sha(here/'summary.json'),maps=len(summary['files']),fixed=count,
            mismatched=0,quadrant_row_major=hist,changed_views=len(changed),raw_winner_rejected_at_480=split,
            raw_winner_rejected_by_actor=names,fixed_hi_float32_boundary=sorted(edge.items()))
data=(json.dumps(result,indent=1,allow_nan=False)+'\n').encode()
p.commit(here/'checks.json',data)
print(result)

