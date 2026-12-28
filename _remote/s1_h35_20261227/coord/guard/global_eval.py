"""Read-only physical-camera near-field queries, same held-out packets; never imported by training."""
from cpu_data import *
from scipy.special import expit
from collections import defaultdict
import argparse
GROWTH=HERE.parent/'growth'
refs=read(GROWTH/'probes.json')
M=W/'s1_registration_20261227'
cams=('CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT')
fac=np.linalg.norm(T[:3,0])
assert refs['source']==sha(GROWTH/'probes.py')
source_functions(GROWTH/'probes.py',{'project','packet_groups'},globals())
entries={
    'D05':(OLD.parent.parent/'formal_SH/complete_005000.pt',5000,R0),
    'I05':(J/'init/r1/job/formal_SH/complete_005000.pt',5000,R0),
    'Z05':(Z1.parent.parent/'formal_SH/complete_005000.pt',5000,R1),
    'H20':(J/'scale/20000/run/complete_020000.pt',20000,R0)}
def calibrated_rays(runtime):
    ori={(r['raw'],r['camera']):r for r in read(read(R0/'config_C.json')['front3_views'])}
    current={(r['raw'],r['camera']):r for r in read(read(runtime/'config_C.json')['front3_views'])}
    groups=packet_groups()
    assert sum(map(len,groups.values()))==106
    err=0.;h=hashlib.sha256();ids=0
    for (t,camera),packets in groups.items():
        assert t%5==4
        older=ori[t,camera];new=current[t,camera]
        before=np.asarray(older['T_source_world_from_camera']);after=np.asarray(new['T_source_world_from_camera'])
        advance=np.array([0.,0.,dz[t] if runtime==R1 else 0.])
        assert np.allclose(before[:3,3]+advance,after[:3,3],rtol=0,atol=1.e-9)
        assert np.array_equal(before[:3,:3],after[:3,:3]) and older['K']==new['K']
        matrix=np.diag([2.,2.,1])@older['K']
        for name,vehicle,p,z in packets:
            with np.load(M/'ref'/(name+'.npz')) as ref:
                good=ref['valid'];pix=ref['uv'][good].astype(float)
                assert np.array_equal(p,np.floor(pix+.5)) and np.array_equal(z,ref['z'][good])
                for data in (name.encode(),ref['beam'][good].tobytes(),pix.tobytes(),z.tobytes()):
                    h.update(data)
            ids+=len(z)
            rays=(np.c_[pix,np.ones(len(pix))]@np.linalg.inv(matrix).T)*z[:,None]
            points=rays@before[:3,:3].T+before[:3,3]+advance
            check=(points-after[:3,3])@after[:3,:3]
            estimate=check@matrix.T
            err=max(err,float(abs(estimate[:,:2]/estimate[:,2:]-pix).max()),float(abs(check[:,2]-z).max()))
    assert ids==12908 and err<1.e-4,(ids,err)
    return groups,current,dict(beam_identity=h.hexdigest(),reproject_max_abs_uv_or_z=err,physical_960=True,heldout_samples=ids,groups=106)
def identify(static_id,table):
    k=int(static_id)
    if k<table['dims']:
        return dict(kind='ordinary',row=int(table['row'][k]),raw=int(table['raw'][k]),uid0=k)
    return dict(kind='supplement',road_index=int(table['supplement_id'][k-table['dims']]),raw=int(table['raw'][k]),uid0=k)
def analyze(tag,path,step,runtime):
    stamp=time.monotonic()
    groups,views,check=calibrated_rays(runtime)
    table=identity(runtime);base=identity(R0) if runtime==R1 else table
    ck=checkpoint(path,step,'SH',runtime,extra=True)
    assert not ck['smoke']
    print(tag,'checkpoint',ck['digest'],round(time.monotonic()-stamp,2),flush=True)
    x,sd,q,op,root,uid=[ck[k] for k in ('xyz','sd','q','op','lineage','uid')]
    assert table['eligible'][root].all() and np.all(np.diff(uid)>0)
    if tag=='H20':
        with np.load(N/'H15.npz') as z:
            assert np.array_equal(uid,z['uid']) and np.array_equal(root,z['lineage'])
            check['h15_uid_lineage_identical']=True
    if tag=='D05':
        with np.load(N/'D05.npz') as z:
            assert str(z['digest'])==ck['digest']
            for k in ('xyz','sd','q','op','lineage','uid'):assert np.array_equal(ck[k],z[k])
    opacity=expit(op);sd=np.exp(sd)/fac
    lives=np.bincount(root,minlength=len(table['pt']))
    stats=[];all_mass=defaultdict(float)
    for (raw,camera),packets in groups.items():
        view=views[raw,camera]
        pose=T@view['T_source_world_from_camera'];pose[:3,:3]/=fac
        K=np.diag([2.,2.,1])@view['K'];r=pose[:3,:3]
        z=(x[:,0]*r[0,2]+x[:,1]*r[1,2]+x[:,2]*r[2,2]-pose[:3,3]@r[:,2])/fac
        sel=np.flatnonzero((z>.19)&(z<10.01)&(opacity>=1./255))
        zcam=(x[sel]-pose[:3,3])@r/fac
        keep=(zcam[:,2]>.2)&(zcam[:,2]<=10.)
        for name,vehicle,p,d in packets:
            mass,hits,co,att=project(p,d,r,sd,q,opacity,root,uid,K,sel[keep],zcam[keep])
            for k,v in mass.items():all_mass[k]+=v
            assert np.all((att>=0)&(att<1))
            stats.append(dict(name=name,vehicle=vehicle,n=len(d),min_z=float(d.min()),mass=float(att.mean()),
                thickness=float(-np.log1p(-att).mean()),n_hits=len(hits),n_roots=len(mass),above_half=int((att>.5).sum()),
                roots=sorted(mass.items(),key=lambda u:-u[1])))
    if tag=='D05':
        old={r['name']:r for r in refs['tags']['D05']['records']}
        for item in stats:
            v=old[item['name']]
            assert v['n']==item['n'] and v['n_hits']==item['n_hits']
            assert abs(item['mass']-v['mass'])<1.e-7
        check['D05_replay']=True
    total=sum(all_mass.values())
    def describe(k):
        return dict(**identify(k,table),alive=int(lives[k]),sum_group_means=float(all_mass.get(k,0.)),
            share=float(all_mass.get(k,0.)/total if total else 0.))
    byrow={int(i):int(k) for k,i in enumerate(table['row'][:table['dims']])}
    sources=[]
    for old_id,_ in refs['tags']['H15']['roots']:
        if old_id>=base['dims']:continue
        ref=identify(old_id,base);i=byrow.get(ref['row'])
        if i is not None:assert table['raw'][i]==ref['raw']
        cur=None if i is None else describe(i)
        sources.append(dict(old=ref,new=cur,eligible=False if i is None else bool(table['eligible'][i])))
    def summary(rows):
        return dict(groups=len(rows),rays=sum(v['n'] for v in rows),
            mean_static_alpha=float(np.mean([v['mass'] for v in rows])),
            mean_optical_thickness=float(np.mean([v['thickness'] for v in rows])),groups_gt_10pct=sum(v['mass']>.1 for v in rows))
    groups_summary={name:summary([v for v in stats if name=='all' or (name=='other' and v['vehicle']!='a11') or name==v['vehicle']]) for name in ['all','a11','other']}
    assert abs(groups_summary['all']['mean_static_alpha']-total/len(stats))<1.e-7
    report=dict(script=sha(__file__),cpu_data=sha(HERE/'cpu_data.py'),projector=sha(GROWTH/'probes.py'),reference=sha(GROWTH/'probes.json'),
        kind=tag,corrected=runtime==R1,checkpoint=str(path),checkpoint_sha=ck['digest'],step=step,checks=check,
        data=dict(views=sha(read(runtime/'config_C.json')['front3_views']),capture_mask=sha(read(runtime/'config_C.json')['capture_box_mask']),
        offsets=sha(S/'offsets.json') if runtime==R1 else None),tagged_H15_sources=sources,
        top=[describe(k) for k in sorted(all_mass,key=lambda k:-all_mass[k])],summary=groups_summary,records=stats,
        method=refs['method'],identity='Match original PLY row + raw, never numerical UID between coordinates. Keep supplements separate. Translate both per-raw vehicle LiDAR reference and real camera center, verify K / rotation / sample identity and original UV depth invariance; corrected learned centers remain in their learned space. Reprojection check uses backprojection of archived UV,Z.')
    dest=G/'evaluation'/(tag+'.json')
    if dest.exists():assert read(dest)['checkpoint_sha']==ck['digest']
    save(dest,report)
    save(HERE/'results'/(tag+'.json'),dict((k,v) for k,v in report.items() if k!='records') | dict(
        packets=[v for v in stats if v['vehicle']=='a11'],details_sha=sha(dest)))
    print(tag,'PASS',groups_summary['all'],[(d['uid0'],round(d['share'],5)) for d in report['top'][:5]],round(time.monotonic()-stamp,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stages',nargs='+');p.add_argument('--checkpoint',type=Path)
    p.add_argument('--corrected',action='store_true');p.add_argument('--step',type=int,default=5000)
    opt=p.parse_args()
    if opt.checkpoint:
        assert len(opt.stages)==1 and opt.stages[0] not in ('D05','H20')
        checked_label(opt.stages[0])
        analyze(opt.stages[0],opt.checkpoint,opt.step,R1 if opt.corrected or opt.stages[0]=='Z05' else R0)
    else:
        for tag in opt.stages:analyze(tag,*entries[tag])
