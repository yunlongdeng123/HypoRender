"""Generate a fixed mask of individual 2K static UIDs from training evidence only."""
from cpu_data import *
import argparse
LIDAR=Q/'s1_nearfield_20261227/lidar/score.py'
CROSS=B/'clone/cross.py'
GROWTH=HERE.parent/'growth'
source_functions(LIDAR,{'test_slabs','slabs','screen'},globals())
source_functions(CROSS,{'scan'},globals())
def contract():
    prior=read(GROWTH/'evidence.json')
    for p in (LIDAR,CROSS,N/'lidar/sweeps.json',B/'clone/space.json'):
        assert sha(p)==prior['source_sha'][str(p)]
    assert sha(GROWTH/'evidence.py')==prior['algorithm']
    return {str(p):sha(p) for p in [LIDAR,CROSS,B/'clone/entrances.py',B/'clone/space.json',N/'lidar/sweeps.json',
        GROWTH/'evidence.py',GROWTH/'evidence.json',S/'offsets.json',S/'seed_rows.npz',HERE/'cpu_data.py',HERE/'prepare.py']}
def scan_candidates(state,table,groups,runtime):
    test_slabs()
    start=time.monotonic()
    cfg,selection=metadata(runtime)
    pt,eligible,time0=[table[k] for k in ('pt','eligible','raw')]
    uid,roots,xyz=[state[k] for k in ('uid','lineage','xyz')]
    assert np.all(uid[1:]>uid[:-1]) and np.all((roots>=0)&(roots<len(pt))) and eligible[roots].all()
    assert len(roots)==len(uid)==len(xyz) and uid.max()<state['next_uid'] and state['step']==2000
    dz_seed=world(xyz)[:,2]-pt[roots,2]
    # Probe the full cohort, including ambiguous coordinates, then veto ambiguities at the end.
    above=(groups['core']&~groups['pole'])[roots]&(dz_seed>cfg['sgcm_dr_m'])
    idx=np.flatnonzero(above)
    assert np.all(table['row'][roots[idx]]>=0)
    n=len(idx)
    print('D02 candidates before beam tests',n,flush=True)
    meta=read(N/'lidar/sweeps.json')
    times=np.array([f['raw'] for f in meta['frames']]);assert times.tolist()==TRAIN
    pos=world(xyz[idx])-meta['anchor']
    raw=time0[roots[idx]]
    assert np.all(np.isin(raw,times))
    # In either branch: p_old = p_now - dz[source] if already corrected.
    # Compare in each sensor's native coordinates, so translations of the beam,
    # ego pose and OBB are implicit and headings remain exactly the same.
    old=pos.copy()
    if runtime==R1:old[:,2]-=dz[raw]
    corrected=old.copy();corrected[:,2]+=dz[raw]
    if runtime==R1:np.testing.assert_allclose(corrected,pos,rtol=0,atol=1.e-10)
    tallies=[];origins=[]
    near=np.full(2*n,np.inf);col=near.copy()
    for j,m in enumerate(meta['frames']):
        t=m['raw'];f=N/'lidar/top'/f'{t:03d}.npz'
        assert sha(f)==m['sha']
        query=np.vstack([old,corrected]);query[n:,2]-=dz[t]
        rays,o=scan(f,query)
        tallies.append(rays);origins.append(o)
        with np.load(f) as z:
            o=z['origin'].astype(float);v=z['unit'].astype(float);v/=np.linalg.norm(v,axis=1,keepdims=True)
            endpoints=np.concatenate([o[b>0]+v[b>0]*b[b>0,None] for b in (z['r'],z['r2'])])
        near=np.minimum(near,cKDTree(endpoints).query(query,k=1,workers=1)[0])
        ratio=np.array([1.,1.,3.])
        col=np.minimum(col,cKDTree(endpoints/ratio).query(query/ratio,k=1,workers=1)[0])
        if j%40==0:print('TOP',j,round(time.monotonic()-start,2),flush=True)
    valid=np.abs(times[:,None]-raw)>=5
    count=np.where(np.tile(valid,(1,2)),np.asarray(tallies),0)
    origin=np.asarray(origins);shifted=origin.copy();shifted[:,2]+=dz[times]
    raw_free=screen(count[:,:n],old,origin)[0]
    new_free=screen(count[:,n:],corrected,shifted)[0]
    near=near.reshape(2,n).min(axis=0);col=col.reshape(2,n).min(axis=0)
    veto=(near<=.15)|(col<=.12)
    sigma=np.exp(state['sd'][idx]).max(1)/np.linalg.norm(T[:3,0])
    expanded=(near<=.15+3*sigma)|(col<=.12+2*sigma)
    unique=groups['unique'][roots[idx]]
    allow=raw_free&new_free&~veto&unique
    strict=raw_free&new_free&~expanded&unique
    newly=state['birth'][idx]==2000
    flags=dict(all=np.ones(n,bool),raw=raw_free,adjusted=new_free,both=raw_free&new_free,
        near_or_column_veto=veto,center_evidence=allow,expanded_veto_evidence=strict)
    byroot={}
    for k in np.unique(roots[idx]):
        sel=roots[idx]==k
        byroot[str(k)]={name:int((sel&mask).sum()) for name,mask in flags.items()}
        byroot[str(k)]['born2000_center_evidence']=int((sel&allow&newly).sum())
    counts={name:dict(n=int(mask.sum()),roots=len(np.unique(roots[idx][mask])),new_on_step=int((newly&mask).sum())) for name,mask in flags.items()}
    if runtime==R0:
        ref=read(GROWTH/'evidence.json')
        assert counts==ref['cohorts']['core_lift'],(counts,ref['cohorts']['core_lift'])
        assert byroot==ref['core_roots']
    choose=idx[allow]
    record=dict(uid=uid[choose],lineage=roots[choose],row=table['row'][roots[choose]],raw=time0[roots[choose]],
        xyz=xyz[choose],birth=state['birth'][choose],near_m=near[allow],column_m=col[allow],
        beam_raw=count[:,:n].sum(0)[allow],beam_adjusted=count[:,n:].sum(0)[allow],dz_seed_m=dz_seed[choose])
    assert np.all(np.isfinite(record['xyz'])) and np.all(record['row']>=0) and np.all(record['birth']<=2000)
    return record,counts,byroot

def prepare(kind,label,ck):
    proof=contract()
    runtime=R0 if kind=='reference' else R1
    ck=Path(ck).absolute()
    if runtime==R0:assert ck==OLD and label=='D02'
    else:
        assert ck.name=='complete_002000.pt' and ck.parent.name in ('test_R','formal_R')
        assert J/'coord' in ck.parents and label!='D02'
        assert read(ck.parent/'loaded_protocol.json')['train_raws']==TRAIN
        assert read(ck.parent/'capture_box_initialization.json')['mask_sha256']==read(read(R1/'config_C.json')['capture_box_receipt'])['native_mask_sha256']
    out=checked_label(label)
    cfg,sel=metadata(runtime)
    assert not (out/'mask.npz').exists() and not (out/'manifest.json').exists(),'Use a fresh output label'
    state=checkpoint(ck,2000,'R',runtime)
    if runtime==R0:
        with np.load(N/'D02.npz') as f:
            assert str(f['digest'])==state['digest']
            for name in ('uid','lineage','xyz','sd','birth'):assert np.array_equal(state[name],f[name])
    else:assert state['smoke']==(ck.parent.name=='test_R')
    print('checked',ck,state['digest'],flush=True)
    table=identity(runtime);groups=road_flags(runtime,table)
    record,counts,byroot=scan_candidates(state,table,groups,runtime)
    assert contract()==proof
    out.mkdir(exist_ok=True,parents=True)
    tmp=out/f'pending-{os.getpid()}.npz'
    with tmp.open('xb') as f:np.savez(f,**record)
    with np.load(tmp,allow_pickle=False) as f:
        assert set(f.files)==set(record)
        for k in f.files:assert np.array_equal(f[k],record[k])
    os.link(tmp,out/'mask.npz');tmp.unlink()
    save(out/'roots.json',byroot)
    m=dict(status='FIXED_UIDS_2K',kind=kind,label=label,runtime=str(runtime),prefix=str(ck),
        prefix_sha=state['digest'],config_hash=state['config_hash'],smoke=state['smoke'],source_hashes=proof,
        uid_total=len(state['uid']),next_uid=state['next_uid'],count=len(record['uid']),counts=counts,
        complete_uid_sha=digest(state['uid']),complete_lineage_sha=digest(state['lineage']),complete_xyz_sha=digest(state['xyz']),
        mask_sha=sha(out/'mask.npz'),roots_sha=sha(out/'roots.json'),selection_sha=sha(cfg['capture_box_mask']),
        config_sha=sha(runtime/'config_C.json'),native_sha=sha(runtime/'engine/scene/gaussian_model.py'),
        model_scale=float(np.linalg.norm(T[:3,0])),split='160 training times, no heldout rays or rendered RGB.',
        rule='Only original ordinary 2K UIDs still alive. Ordinary no-pole road core with unambiguous capture, +0.50m from own seed, both coordinate screens and no 15cm center / 12cm column veto. No inherited block. Zero mask valid and must be reported as no intervention.',
        support='Direct native first-valid TOP beams with expanded-object slab veto. Minimum 12 crossing beams and 4 frames with >=2. Source gap >=5. Require angular and translation diversity. Any first or second return can veto.',
        actual_training_updates=0)
    save(out/'manifest.json',m)
    print('PASS',m['count'],m['counts']['center_evidence'],m['mask_sha'],flush=True)
    return m
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('kind',choices=['reference','corrected'])
    parser.add_argument('--label')
    parser.add_argument('--checkpoint',type=Path)
    opt=parser.parse_args()
    before=opt.kind=='reference'
    prepare(opt.kind,opt.label or ('D02' if before else 'z1'),opt.checkpoint or (OLD if before else Z1))
