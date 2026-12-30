"""Resolve scene-065 temporal proposals and retain per-pixel decision reasons."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from mask_fields import *
INDEX=read(E/'index.json')
assert INDEX['source']==sha(HERE/'mask_fields.py') and INDEX['projection']==sha(BASE/'projection_guard.py')
assert INDEX['laser']==sha(M/'laser/index.json') and len(INDEX['files'])==597
REASONS={0:'static clear',1:'verified native prior',2:'single active geometry and vehicle semantic',
    3:'motion-compensated multiframe surface',4:'multiframe support with direct hit outside vehicle semantic',
    5:'manual interior repair in old zero-ID region',6:'trusted native static RGB only',240:'outside calibrated image',241:'unresolved foreground or semantic',
    242:'unresolved overlap',243:'inactive or unknown contender',244:'insufficient temporal margin',
    245:'native dynamic or instance veto on static'}
ROAD=F/'side_masks/manifest.json'
assert sha(ROAD)=='7a4e211d10d6fde523df596111a6d89c8564acd72c603d7ba5a1e51e54d182fb'
RDATA=read(ROAD)
assert len(RDATA['masks'])==398 and Path(RDATA['folder'])==ROAD.parent/'packed'
def road(i,k):
    assert k in (1,2)
    f=Path(RDATA['folder'])/f'{i:03}_{CAMS[k]}.npy'
    assert sha(f)==RDATA['masks'][f.name]
    return np.unpackbits(np.load(f,allow_pickle=False)).reshape(SHAPE).astype(bool)
def readfields(i,k):
    f=E/name(i,k)
    assert sha(f)==INDEX['files'][f.name]
    with np.load(f,allow_pickle=False) as data:return dict(data.items())
SHORT=np.zeros(256,bool)
for a,track in TRACK.items():SHORT[a]=len(track)<3
def decide(m,sem,valid,prior,dynamic):
    solo=m['solo'];win=m['win'];top=m['top'];runner=m['second']
    votes=m['votes'];exact=m['exact']
    inactive=m['inactive'];conflict=m['conflict']
    out=np.full(SHAPE,255,'B');why=np.full(SHAPE,241,'B')
    why[conflict]=242
    why[inactive]=243
    why[(runner>0)&(top<runner+3)]=244
    car=(sem>=13)&(sem<=18)
    static=solo==0
    if prior is not None:
        why[static&((prior!=0)|dynamic)]=245
        static&=(prior==0)&~dynamic
    def put(idx,labels,reason):
        out[idx]=labels if np.isscalar(labels) else labels[idx]
        why[idx]=reason
    put(static,0,0)
    if prior is None:put(OK[solo],solo,2)
    clear=valid&OK[win]&(votes>=2)&(top>=runner+2)&(2*top>=3*runner)
    strong=clear&(votes>=3)&(exact>=1)&(top>=runner+5)
    if prior is not None:
        trusted=valid&car&OK[prior]&m['feasible']&(~inactive|((win==prior)&clear))
        put(trusted,prior,1)
        # The native camera already separates most touching vehicles. A disagreeing
        # surface may veto that identity but may not repaint a reliable contour.
        # Very short tracks lack matching multiframe support. Reject a native
        # short-track ID only with a corroborated direct hit from its competitor.
        foreign=trusted&(prior!=win)
        contested=foreign&clear&(~SHORT[prior]|strong)
        put(contested,255,244)
        clear&=~foreign
        # An unlabeled native hole is filled only with repeated support. Erode
        # conflicting native boundaries unless at least one vote is a direct hit.
        boundary=(cv2.dilate(OK[prior].astype('B'),tl.K5)>0)&(prior==0)
        clear&=~boundary|(exact>=1)|(votes>=4)
        # A competing surface adjacent to a known vehicle cannot expand into
        # that contour on one isolated vote.
        near=conflict&clear&(prior==0)
        for a in np.unique(win[near]):
            linked=cv2.dilate((prior==a).astype('B'),tl.K5)>0
            clear&=~(near&(win==a))|((linked&(exact>=1))|((exact>=2)&(top>=runner+5)))
    put(clear&car,win,3)
    # Two direct hits or one direct hit corroborated by at least three nearby scans.
    support=(exact>=2)|((exact>=1)&(votes>=4)&(top>=11))
    put(clear&~car&support&(top>=2*runner)&(sem!=11)&(sem!=12)&(sem!=10),win,4)
    why[~valid]=240
    assert not (OK[out]&~valid).any() and not ((out==0)&m['covered']).any()
    return out,why
def scene(i,k,native,dynamic):
    _,sem,valid,_,old=tl.read_masks(V[i,CAMS[k]])
    prior=remap(native) if not k else None
    m=readfields(i,k)
    phy,why=decide(m,sem,valid,prior,remap(dynamic.astype('B'),fill=1)>0 if not k else None)
    if k:
        tr=phy;rt=why
        static_ok=tr==0
        permitted=road(i,k)
        assert not np.any(permitted&((old!=255)|~valid|(sem!=0)))
        # Original independent road-only support is never turned into an instance or a static seed.
        veto=m['inactive']|m['conflict']|(m['top']>0)|OK[tr]
        road_ok=permitted&(tr==255)&(cv2.dilate(veto.astype('B'),tl.K5)==0)
    else:
        before,_=tl.front(i,tl.OLD,hashlib.sha256())
        patch=before!=native
        assert np.all(before[patch]==0) and np.all(native[patch]==4) and np.all(dynamic[patch])
        manual=(remap(patch.astype('B'),fill=0)>0)&valid
        assert not (manual&OK[phy]&(phy!=4)).any()
        phy[manual]=4;why[manual]=5
        tr=remap(phy,NATIVE);rt=remap(why,NATIVE,240)
        tr[patch]=4;rt[patch]=5
        veto=(tr==0)&((native!=0)|dynamic)
        tr[veto]=255;rt[veto]=245
        static_ok=tr==0
        road_ok=np.zeros(SHAPE,bool)
        # RGB-only background inside enlarged active footprints. No such pixel may initialize
        # geometry or supervise static depth. Outside the calibrated footprint abstain.
        empty=(native==0)&~dynamic
        danger=m['inactive']|(m['top']>0)|~valid|(sem>10)|OK[phy]
        interior=cv2.dilate(danger.astype('B'),tl.K5)==0
        safe=(remap(interior.astype('B'),NATIVE,0)>0)&(cv2.erode(empty.astype('B'),tl.K5)>0)
        fill=(tr==255)&empty&safe
        tr[fill]=0;rt[fill]=6
    return dict(train=tr,physical=phy,reason_train=rt,reason_physical=why,
                static_ok=static_ok,road_ok=road_ok),old,valid,sem
def sanity(d):
    assert set(d)=={'train','physical','reason_train','reason_physical','static_ok','road_ok'}
    for key,code in [('static_ok',0),('road_ok',255)]:
        assert d[key].dtype==bool and d[key].shape==SHAPE and np.all(d['train'][d[key]]==code)
    assert not (d['static_ok']&(d['reason_train']==6)).any()
    for grid in ('train','physical'):
        a,r=d[grid],d['reason_'+grid]
        assert a.shape==r.shape==SHAPE and a.dtype==r.dtype==np.uint8
        assert np.all(OK[a]|(a==0)|(a==255))
        assert np.array_equal(a==0,(r==0)|(r==6)) and np.array_equal(a==255,r>=240)
        assert np.all(np.isin(r,list(REASONS)))
def run(write):
    resources()
    h=hashlib.sha256()
    rows=[]
    for i in range(199):
        native,dynamic=tl.front(i,tl.FULL,h)
        for k,cam in enumerate(CAMS):
            d,*_=scene(i,k,native,dynamic)
            sanity(d)
            p=DEST/name(i,k)
            if write:digest=arrays(p,d)
            else:
                with np.load(p,allow_pickle=False) as z:
                    assert set(z.files)==set(d) and all(np.array_equal(z[key],a) for key,a in d.items())
                digest=sha(p)
            rows.append(dict(raw=i,camera=cam,index=k,file=p.name,sha256=digest))
        if i%50==0:print('MASK',i,resources(),flush=True)
    assert h.hexdigest()==INDEX['front']
    doc=dict(schema='hyporender.identity-masks.v1',rows=rows,source=sha(Path(__file__)),fields=sha(E/'index.json'),
             train='native front nearest grid; rectified sides',physical='rectified all cameras',shape=list(SHAPE),
             dtype='uint8',static_ok='bool on train grid, seed and static depth only',road_ok='bool on train grid, dedicated road only',side_masks=sha(ROAD),static=0,ignore=255,actors=ACT,reasons={str(k):v for k,v in REASONS.items()})
    f=DEST/'manifest.json'
    if write:report(f,doc)
    assert read(f)==doc
    print('MANIFEST',sha(f))
if __name__=='__main__':
    assert sys.argv[1:] in (['--write'],['--verify'])
    run('--write' in sys.argv)
