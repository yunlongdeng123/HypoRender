"""CPU-only static centre clearance audit. The training split determines every candidate and veto.
Usage: CUDA_VISIBLE_DEVICES='' /root/autodl-tmp/envs/drivingeditor/bin/python -Bu coord/clearance/audit.py [--z10]
"""
from pathlib import Path
import os,sys
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.dont_write_bytecode=True
HOME=Path(__file__).resolve().parent
sys.path.insert(0,str(HOME.parent/'guard'))
from cpu_data import *
from scipy.special import expit
import struct,cv2
cv2.setNumThreads(1)
assert sha(HERE/'cpu_data.py')=='8b7548c4ccc90ae266b20b6b97ec4753ba741f728cf980f96b8921cf615e6789'
L=N/'lidar'
V=Q/N.name/'lidar'
X=read(L/'sweeps.json')
assert sha(L/'sweeps.json')=='51056ffe505f39e9d90c1ab904bab69702932648cbfbd95295e4464d70ff90ba'
assert X['extract']==sha(V/'extract.py') and sha(V/'score.py')=='0d6e5ef63f39eaa87f7a424d7941c32762ff2dce68dc6960ce59aea76b0c88ae'
assert [f['raw'] for f in X['frames']]==TRAIN and len(TRAIN)==160
cams=('CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT')
source_functions(V/'score.py',{'screen','slabs','test_slabs','group','scan'},globals())
test_slabs()
anchor=np.array(X['anchor'])
fac=np.linalg.norm(T[:3,0])
pins={'D05':'c943db1a6b159f91e909389995f1c456f3767c37b076644ceafed3ad2821be81','H15':'50601cd2c25d330a93f852431c5813e873af46b620286f4e3f7e07bbca532702'}
def views(rt):
    cfg=read(rt/'config_C.json')
    assert sha(cfg['front3_views'])==cfg['front3_views_sha256']
    tr={(r['raw'],r['camera']):r for r in read(cfg['front3_views']) if r['raw'] in TRAIN}
    assert len(tr)==480
    return tr
def load(tag):
    if tag in pins:
        p=N/(tag+'.npz')
        assert sha(p)==pins[tag]
        with np.load(p) as mat:
            a={k:mat[k] for k in ['uid','xyz','lineage','birth','sd','op']}
            a['digest']=str(mat['digest'])
            assert a['digest']==('c8fa1a8924b6aeb763dc636a43e21a947cfa02992cbab70e3224ecd391c3d8cc' if tag=='D05' else '1eea6c0cc2b2a48d542d68c899b43fedf537574e65c64bc7bd0c8b24b6cc0209')
    else:
        assert tag in ('Z05','Z10')
        step=int(tag[1:])*1000
        p=J/('coord/trials/z1/job/formal_SH/complete_005000.pt' if tag=='Z05' else 'scale_z/10000/run/complete_010000.pt')
        a=checkpoint(p,step,'SH',R1,extra=True)
        assert not a['smoke']
        if tag=='Z05':assert a['digest']=='90257e3df873db8dd7dc57d307d13f4f5da877183b05f63dfcb0ec65e98a5fd3'
    return a
def pct(x):
    if not len(x):return None
    assert np.isfinite(x).all()
    return np.round(np.quantile(x,[0,.1,.5,.9,1]),6).tolist()
def candidates(tag):
    rt=R1 if tag.startswith('Z') else R0
    tr=views(rt)
    ctrs=np.array([np.array(tr[i,c]['T_source_world_from_camera'])[:3,3] for i in TRAIN for c in cams])
    a=load(tag)
    world_points=world(a['xyz'])
    dist,nearest=cKDTree(ctrs).query(world_points,distance_upper_bound=.500001)
    chosen=np.flatnonzero(dist<=.5)
    center=world_points[chosen]
    distances=np.stack([cKDTree(ctrs[k::3]).query(center)[0] for k in range(3)],1)
    assert np.allclose(distances.min(1),dist[chosen])
    uid=a['uid'][chosen].ravel()
    assert len(uid)==len(np.unique(uid))
    ids=a['lineage'][chosen].ravel()
    sig=np.exp(a['sd'][chosen]).max(1)/fac
    stats=dict(checkpoint=a['digest'],static=len(dist),selected=len(chosen),lineages=len(np.unique(ids)),uid_hash=digest(np.sort(uid).astype('<i8')),
       within_per_cam=(distances<=.5).sum(0).tolist(),distance_m=pct(dist[chosen]),sigma_m=pct(sig),opacity=pct(expit(a['op'][chosen])),
       closest_raws=len(np.unique(nearest[chosen]//3)),near_at_radius={str(k):int((dist[chosen]<=k).sum()) for k in [.1,.2,.3,.4,.5]})
    print(tag,stats,flush=True)
    return SimpleNamespace(rt=rt,center=center,uid=uid,sig=sig,d=dist[chosen],line=ids,tag=tag,stats=stats)

raw_source=W/'s1_multiview_a9_20261204'
sys.path.append(str(W/'simagent_20261218/runtime/shared'))
from waymo_open_dataset import dataset_pb2 as pb
sys.path.append(str(raw_source/'code'))
from fast_matrix import matrix
assert sha(raw_source/'code/fast_matrix.py')=='c31fe4892d69cf1cdb2cc9106701fc260163a783ca86e493f8f6593813187ee3'
def frames():
    path=Path(read(raw_source/'data/receipt.json')['source'])
    digest_source=hashlib.sha256()
    with path.open('rb') as f:
        for i in range(199):
            header=f.read(12)
            size=struct.unpack('<QI',header)[0]
            raw=f.read(size);tail=f.read(4)
            digest_source.update(header);digest_source.update(raw);digest_source.update(tail)
            if i in TRAIN:yield i,pb.Frame.FromString(raw)
        assert not f.read(1)
    assert digest_source.hexdigest()==X['source']
def peripheral(frame):
    # Four non-TOP lasers have one vehicle pose per raw. TOP uses cached individual beam poses.
    ego=np.array(frame.pose.transform).reshape(4,4)
    ego[:3,3]-=anchor
    configs={l.name:l for l in frame.context.laser_calibrations}
    clouds=[];counts=np.zeros((5,2),int)
    assert sorted(l.name for l in frame.lasers)==[1,2,3,4,5]
    for l in frame.lasers:
        if l.name==1:continue
        cal=configs[l.name]
        M=np.array(cal.extrinsic.transform).reshape(4,4)
        pose=ego@M
        for j,ret in enumerate((l.ri_return1,l.ri_return2)):
            depth=matrix(ret.range_image_compressed,pb)[:,:,0]
            h,w=depth.shape
            y,x=np.nonzero(depth>0)
            counts[l.name-1,j]=len(x)
            inc=np.array(cal.beam_inclinations) if cal.beam_inclinations else cal.beam_inclination_min+((np.arange(h)+.5)/h)*(cal.beam_inclination_max-cal.beam_inclination_min)
            el=inc[::-1][y]
            az=np.pi*(1-(2*x+1)/w)-np.arctan2(M[1,0],M[0,0])
            rays=np.c_[np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)]
            clouds.append((rays*depth[y,x,None])@pose[:3,:3].T+pose[:3,3])
    return np.concatenate(clouds),counts

def expanded_scan():
    # The historical free-space predicate is unchanged. Every physical return
    # of all five sensors is an endpoint veto, even inside an NLZ.
    code=(V/'score.py').read_text()
    fn=ast.get_source_segment(code,next(n for n in ast.parse(code).body if getattr(n,'name','')=='scan'))
    assert fn.count('tree=cKDTree(endpoints)')==1
    fn=fn.replace('pos,sig,groups):','pos,sig,groups,other):').replace('tree=cKDTree(endpoints)',
           'endpoints=np.concatenate((endpoints,other))\n    tree=cKDTree(endpoints)')
    ns=dict(globals())
    exec(fn,ns)
    return ns['scan']
def prior(arm,sources):
    table,flags=sources
    line=arm.line
    assert np.all(table['eligible'][line])
    # Check geometric support at current centres separately from labels of the ancestral seed.
    def query(pts):
        return cKDTree(pts).query(arm.center,workers=1)[0]
    with np.load(arm.rt/'cache/road_map.npz') as f:
        road=query(world(f['xyz']))
    polepoints=table['pt'][flags['pole']]
    roadpoints=table['pt'][flags['core']]
    pole=query(polepoints);roadseed=query(roadpoints)
    arm.line_flags=dict(raw=table['raw'][line],row=table['row'][line],road=flags['core'][line],
        pole=flags['pole'][line],displacement=np.linalg.norm(table['pt'][line]-arm.center,axis=1))
    arm.support=dict(road_map=road,road_returns=roadseed,pole_returns=pole)
    print('training_support',arm.tag,'references',len(roadpoints),len(polepoints),'closest',[(k,float(v.min())) for k,v in arm.support.items()],flush=True)
def measure(arms):
    tool=expanded_scan()
    for rt in set(a.rt for a in arms):
        seeds=identity(rt)
        flags=road_flags(rt,seeds)
        for arm in arms:
            if arm.rt==rt:prior(arm,(seeds,flags))
        del seeds,flags
    widths=[len(a.uid) for a in arms]
    pos=np.concatenate([a.center for a in arms])-anchor
    sig=np.concatenate([a.sig for a in arms])
    shift=np.repeat(np.array([a.rt==R1 for a in arms]),widths)
    shot=[];sensors=np.zeros((5,2),int)
    start=time.monotonic()
    for i,f in frames():
        entry=X['frames'][len(shot)]
        assert i==entry['raw']
        path=L/'top'/f'{i:03}.npz'
        assert sha(path)==entry['sha']
        other,counts=peripheral(f)
        counts[0]=entry['first'],entry['second']
        sensors+=counts
        # Translate candidate centre into the same held-fixed raw scan coordinate system.
        xyz=pos.copy();xyz[:,2]-=dz[i]*shift
        answer=tool(path,xyz,sig,group(xyz),other)
        shot.append(answer[:5])
        if len(shot)%20==0 or len(shot)==1:print('scans',len(shot),round(time.monotonic()-start,2),flush=True)
    assert len(shot)==160 and np.all(sensors>0)
    counts,veto,col,near,origins=map(np.stack,zip(*shot))
    for arm,sel in zip(arms,np.split(np.arange(len(pos)),np.cumsum(widths)[:-1])):
        sensor=origins.copy()
        if arm.rt==R1:sensor[:,2]+=dz[TRAIN]
        cc=counts[:,sel,1]
        free,strong,baseline,angle,bins=screen(cc,pos[sel],sensor)
        arm.observation=dict(direct=(near[:,sel]<=.15).sum(0),nearest=near[:,sel].min(0),sphere_veto=(veto[:,sel]>0).sum(0),
            column_veto=col[:,sel].sum(0),beams=cc.sum(0),blocked=counts[:,sel,3].sum(0),frames=(cc>0).sum(0),
            free=free,strong=strong,baseline=baseline,angle=angle,bins=bins)
    return sensors

def report(arm):
    d=arm.observation
    valid=(d['sphere_veto']==0)&(d['column_veto']==0)&(arm.sig<=.2)
    protected=np.logical_or.reduce([values<=.15+3*arm.sig for values in arm.support.values()])
    flags=dict(any_15cm=d['direct']>0,repeat_15cm=d['direct']>=2,sphere=d['sphere_veto']>0,column=d['column_veto']>0,
        large=arm.sig>.20,near_training_surface=protected,free=d['free'],any_crossing=d['beams']>0,clean=valid&~protected,
        confirmed=valid&d['free']&~protected,conflict=(~valid|protected)&d['free'],source_road=arm.line_flags['road'],source_pole=arm.line_flags['pole'])
    def counts(m):
        return dict(n=int(m.sum()),**{k:int((m&f).sum()) for k,f in flags.items()})
    a=arm.stats
    a['aggregate']=counts(arm.d<=.5)
    a['quantiles']={k:pct(v) for k,v in {**d,**arm.support}.items() if k!='free'}
    a['lineages_summary']=[]
    for l in np.unique(arm.line):
        m=arm.line==l
        q=arm.line_flags
        a['lineages_summary'].append(dict(lineage=int(l),raw=int(q['raw'][m][0]),ply_row=int(q['row'][m][0]),
            separation_m=pct(q['displacement'][m]),near_m=pct(d['nearest'][m]),**counts(m)))
    a['bands']=[dict(limit=x,**counts((arm.d>x-.100001)&(arm.d<=x))) for x in (.1,.2,.3,.4,.5)]
    if arm.tag=='Z05':
        old=HERE/'witness67.json'
        assert sha(old)=='215b79097e0fc884eb5bee89af3866290a26fcde05eb886ff76b29d61cc003b2'
        rows=read(old)['rows']
        ix=np.isin(arm.uid,[v['uid'] for v in rows])
        detail=[]
        for j in np.flatnonzero(ix):
            detail.append(dict(uid=int(arm.uid[j]),distance=float(arm.d[j]),sigma=float(arm.sig[j]),
                **{k:v[j].item() for k,v in {**d,**arm.support,**flags}.items()}))
        a['external_diagnostic']=dict(source=sha(old),total=len(rows),included=counts(ix),details=detail)
    print('summary',arm.tag,a['aggregate'],flush=True)
    return a
def main(extend):
    arms=[candidates(k) for k in (['Z10'] if extend else ['D05','Z05','H15'])]
    sensors=measure(arms)
    out=dict(source=sha(__file__),lidar=X['source'],cache=sha(L/'sweeps.json'),score=sha(V/'score.py'),train=TRAIN,
        cameras=cams,returns_by_sensor=sensors.tolist(),offsets=sha(S/'offsets.json'),quantile_order=[0,.1,.5,.9,1],
        methods={a.tag:report(a) for a in arms},notes=[
        'Only distances within 0.5 m of the 480 training camera centres select static centres. The external diagnostic is joined after every predicate is frozen. No live mask or training edit.',
        'Direct protection counts any training scan with a return within 15 cm. Both returns of all five sensors can veto including NLZ. Sphere veto is 15 cm plus three max sigmas, column veto uses scaled z/3 radius 12 cm plus two max sigmas.',
        'Training road map and original road or pole-labelled seeds are checked at the current location. The ancestral semantic label alone does not prove current support.',
        'Free evidence uses original deskewed TOP segments, requiring positive first range, non-NLZ, centre within 6 cm, 2.5 to 35 m, margin 40 cm plus two sigmas before return or expanded object. At least 12 crossings, 4 frames each with 2, 3 origin cells, 3 m baseline, 15 degrees.',
        'Clean requires max sigma <=20 cm, neither return veto and no training surface within the sphere. Confirmed additionally requires diverse free evidence. Lack of support alone never proves free space.'])
    path=HOME/('z10.json' if extend else 'summary.json')
    data=json.dumps(out,indent=1,allow_nan=False)+'\n'
    if path.exists():assert path.read_text()==data
    else:path.write_text(data)
    print('PASS',path,sha(path),flush=True)
if __name__=='__main__':main('--z10' in sys.argv)

