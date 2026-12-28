"""CPU-only fixed-UID audit, no edits. Use preview for 2K only, final after side.sh Z05."""
from cpu_data import *
from scipy.special import expit
import global_eval as rays
from collections import Counter,defaultdict
import argparse

PLAN=G/'z1'
MET=read(PLAN/'manifest.json')
PROOF=read(PLAN/'verified.json')
assert sha(PLAN/'mask.npz')==MET['mask_sha']==PROOF['mask']
assert sha(PLAN/'manifest.json')==PROOF['manifest'] and PROOF['status']=='CPU_MASK_REPLAY_BITWISE_EQUAL'
assert not MET['smoke'] and Path(MET['prefix'])==Z1 and MET['prefix_sha']==PROOF['checkpoint']
assert sha(HERE/'global_eval.py')=='742b8eddc0c7b008aa748fd66eec07989eabf6d7572e9a17f2c03c7cb2707725'
with np.load(PLAN/'mask.npz') as f:fixed={k:f[k] for k in f.files}
watch=fixed['uid'];families=np.unique(fixed['lineage'])
assert len(watch)==17 and len(families)==5 and np.all(np.diff(watch)>0)
scale=np.linalg.norm(T[:3,0])
root_raw={int(k):int(fixed['raw'][fixed['lineage']==k][0]) for k in families}
root_row={int(k):int(fixed['row'][fixed['lineage']==k][0]) for k in families}
cfg,sel=metadata(R1)
assert sha(S/'seed_rows.npz')==sel['seed_rows_sha256']
with np.load(S/'seed_rows.npz') as z:
    for k,row in root_row.items():
        assert z['kept'][row] and z['uid'][row]==k and z['raw'][row]==root_raw[k]
with np.load(cfg['capture_box_mask']) as z:seed={int(k):world(z['xyz_model'][k]) for k in families}
assert sha(R1/'engine/scene/gaussian_model.py')==MET['native_sha']
z5=Z1.parent.parent/'formal_SH/complete_005000.pt'
def side_gate():
    cdir=J/'coord';s=HERE/'results/Z05.json'
    assert (cdir/'side.exit').read_text().strip()=='0'
    proof=read(s)
    assert proof['kind']=='Z05' and proof['corrected'] and proof['step']==5000
    assert proof['script']==sha(HERE/'global_eval.py')
    done=read(z5.parent/'finished.json')
    assert done['status']=='TRAIN_CHECKPOINT_COMPLETE' and done['step']==5000 and Path(done['checkpoint'])==z5
    assert not done['counters']['smoke'] and done['origin']['sha256']==MET['prefix_sha']
    assert proof['checkpoint_sha']==read(z5.with_suffix('.pt.json'))['sha256']
    assert proof['details_sha']==sha(G/'evaluation/Z05.json')
    assert not (z5.parent/'clone_guard.json').exists()
    return proof

def load_state(path,step):
    if step>2000:side_gate()
    import torch
    assert torch.get_num_threads()==1 and not torch.cuda.is_initialized()
    m=read(path.with_suffix('.pt.json'))
    assert m['step']==step and m['method']==('R' if step==2000 else 'SH')
    assert m['status']=='COMPLETE_STATE_SAVED' and path.stat().st_size==m['bytes'] and sha(path)==m['sha256']
    if step>2000:assert m['origin']['sha256']==MET['prefix_sha']
    else:assert m['sha256']==MET['prefix_sha']
    with path.open('rb') as f:zipfile=f.read(2)==b'\x1f\x8b'
    with (gzip.open(path,'rb') if zipfile else path.open('rb')) as f:
        obj=torch.load(f,map_location='cpu',weights_only=False)
    assert obj['config_hash']==MET['config_hash'] and not obj['counters']['smoke']
    assert obj['step']==obj['counters']['optimizer_updates']==step
    assert obj['runtime']['static']==dict(no_time_split=True,t_grad=False)
    assert obj['source_sha256']['engine/scene/gaussian_model.py']==MET['native_sha']
    st=obj['static'];sg=st[14]['sgcm_lineage_v1']
    assert next(g['lr'] for g in st[14]['param_groups'] if g['name']=='t')==0
    def array(t):return t.detach().cpu().numpy()
    a=dict(uid=array(obj['unique_rows']['static']['uid']).copy(),root=array(sg['lineage_ids']).copy(),
        birth=array(obj['local']['static']['birth']).copy(),step=step,digest=m['sha256'])
    for k,v in [('x',st[1]),('s',st[4]),('q',st[5]),('op',st[6][:,0]),('t',st[7][:,0]),('blocked',sg['clone_blocked'])]:
        a[k]=array(v).copy()
    assert np.all(np.diff(a['uid'])>0) and np.all(np.diff(a['birth'])>=0)
    assert np.array_equal(a['birth']<=2000,a['uid']<MET['next_uid'])
    ix=np.flatnonzero(np.isin(a['root'],families))
    # Raw, unactivated values. Clone candidates inherit all of these fields.
    sig=[array(st[k])[ix].reshape(len(ix),-1) for k in (1,2,3,4,5,6,7,8,9)] if len(ix) else []
    a['signature']={int(i):digest(v) for i,v in zip(ix,np.concatenate(sig,axis=1) if sig else [])}
    if step==2000:
        assert digest(a['uid'])==MET['complete_uid_sha'] and digest(a['x'])==MET['complete_xyz_sha']
        assert digest(a['root'])==MET['complete_lineage_sha']
        take=np.searchsorted(a['uid'],watch)
        assert np.array_equal(a['uid'][take],watch) and np.array_equal(a['root'][take],fixed['lineage'])
        assert np.array_equal(a['x'][take],fixed['xyz'])
    del obj,st,sg,sig
    gc.collect()
    assert not torch.cuda.is_initialized()
    return a

def lineage(a,start):
    u=a['uid'];l=a['root'];b=a['birth'];focus=np.isin(l,families);w=np.isin(u,watch)
    old=b<=2000;where=np.searchsorted(start['uid'],u[old])
    assert np.array_equal(u[old],start['uid'][where]) and np.array_equal(l[old],start['root'][where])
    assert np.array_equal(start['t'][where],a['t'][old])
    assert not np.any(w&~focus)
    latest=b==a['step']
    if a['step']>=15000:assert not latest.any()
    bound=u[latest&(np.exp(a['s'].max(1))<.01/1.6*(1.-1e-5))].max(initial=-1)
    assert np.all((b[latest]%100)==0)
    # Copies with largest sigma below the possible split floor bound the clone prefix
    # at this event. Require a retained older exact signature as an independent test.
    exact={};possible=Counter();single=Counter()
    for j in np.flatnonzero(focus&latest&(u<=bound)):
        parents=[int(u[i]) for i in np.flatnonzero((l==l[j])&~latest) if a['signature'][int(i)]==a['signature'][int(j)]]
        if not parents:continue
        exact[int(j)]=parents
        for pid in set(parents)&set(watch.tolist()):possible[pid]+=1
        if len(parents)==1 and parents[0] in watch:single[parents[0]]+=1
    def summary(roots):
        sel=np.isin(l,roots);before=np.isin(start['root'],roots)
        new=sel&~old
        regular=new&(b%100==0);offset=new&(b%100==50)
        assert np.array_equal(regular|offset,new)
        match=np.zeros(len(b),bool)
        for k in roots:
            tags=np.unique(start['t'][(start['root']==k)&np.isin(start['uid'],watch)])
            match|=(l==k)&np.isin(a['t'],tags)
        hit=sel&w;oldalive=int((old&sel).sum());events={}
        for step in np.unique(b[new]):
            q=new&(b==step);events[int(step)]=[int(q.sum()),int((q&match).sum())]
        selected=np.flatnonzero(sel)
        dz=np.asarray([world(a['x'][i])[2]-seed[int(l[i])][2] for i in selected])
        exact_set=[i for i in exact if sel[i]]
        return dict(roots=[int(k) for k in roots],n2k=int(before.sum()),survivors2k=oldalive,missing2k=int(before.sum()-oldalive),
            flagged2k=int(np.isin(fixed['lineage'],roots).sum()),flagged_alive=int(hit.sum()),total=int(sel.sum()),
            new=int(new.sum()),new_ordinary=int(regular.sum()),new_sgcm=int(offset.sum()),
            ordinary_with_matching_t=int((regular&match).sum()),t_values=np.unique(a['t'][sel]).size,
            sgcm_clone_exhausted=int((sel&a['blocked']).sum()),latest_newborns=int((sel&latest).sum()),
            latest_clone_signatures=len(exact_set),latest_with_watch_candidate=sum(any(pid in watch for pid in exact[i]) for i in exact_set),
            latest_unique_watch_parent=sum(len(exact[i])==1 and exact[i][0] in watch for i in exact_set),
            height_relative_to_seed_m=np.round(np.percentile(dz,[0,50,90,100]),5).tolist() if len(dz) else [],
            birth_steps=events)
    detail=[]
    for pos,k in enumerate(watch):
        i=int(np.searchsorted(u,k));r=int(fixed['lineage'][pos]);alive=i<len(u) and u[i]==k
        row=dict(uid=int(k),root=r,raw=root_raw[r],ply_row=root_row[r],born=int(fixed['birth'][pos]),alive=bool(alive),
             latest_matching_children=int(possible[k]),latest_unique_matches=int(single[k]))
        if alive:
            p=world(a['x'][i]);q=world(fixed['xyz'][pos])
            row.update(displacement_since2k_m=float(np.linalg.norm(p-q)),z_rel_source_m=float(p[2]-seed[r][2]),
                peak_opacity=float(expit(a['op'][i])),sigma_max_m=float(np.exp(a['s'][i]).max()/scale))
        detail.append(row)
    return dict(step=a['step'],checkpoint=a['digest'],uids=detail,total=summary(families),
        by_origin={str(k):dict(summary([k]),row=root_row[int(k)],raw=root_raw[int(k)]) for k in families})

def sample_groups(a,tag):
    groups,views,checks=rays.calibrated_rays(R1)
    rootset=set(families.tolist());watchset=set(watch.tolist())
    reference=None
    if tag:
        ref=read(G/'evaluation'/(tag+'.json'))
        assert ref['checkpoint_sha']==a['digest'] and ref['checks']['beam_identity']==checks['beam_identity']
        reference={r['name']:r for r in ref['records']}
    focus=np.isin(a['root'],families)
    subset=np.flatnonzero(focus) if reference is None else np.arange(len(a['uid']))
    x=a['x'];s=np.exp(a['s'])/scale;q=a['q'];op=expit(a['op']);l=a['root'];u=a['uid']
    group_rows=[];mass_by_uid=defaultdict(float);total=0.
    for (raw,cam),items in groups.items():
        if reference:
            # The archived front-to-back weights are nonnegative. A root absent
            # from a full packet cannot contain a contributing watched UID.
            items=[(name,v,p,d) for name,v,p,d in items if any(k in rootset for k,m in reference[name]['roots'])]
            if not items:continue
        view=views[raw,cam];pose=T@view['T_source_world_from_camera'];pose[:3,:3]/=scale
        K=np.diag([2.,2.,1])@view['K'];rot=pose[:3,:3]
        xyz=(x[subset]-pose[:3,3])@rot/scale
        good=(xyz[:,2]>.2)&(xyz[:,2]<=10)&(op[subset]>=1./255)
        for name,v,p,d in items:
            m,h,co,att=rays.project(p,d,rot,s,q,op,l,u,K,subset[good],xyz[good])
            if reference:
                assert abs(att.mean()-reference[name]['mass'])<1.e-6
                assert abs(sum(m.get(k,0) for k in rootset)-sum(w for k,w in reference[name]['roots'] if k in rootset))<1.e-6
            same=focus[h];marked=np.isin(u[h],watch)
            for i,w in zip(u[h[marked]],co[marked]):mass_by_uid[int(i)]+=float(w)
            if same.any():
                group_rows.append(dict(name=name,all_family=float(co[same].sum()),watch=float(co[marked].sum()),
                    post2k=float(co[same&(a['birth'][h]>2000)].sum()),distinct_ids=int(same.sum())))
    total=sum(r['mass'] for r in reference.values()) if reference else None
    sums={k:sum(v[k] for v in group_rows) for k in ('all_family','watch','post2k')}
    return dict(tag=tag,mode='full dynamic-free near-layer weight' if reference else '2K, five families isolated upper bound',
        checks=checks,positive_groups=len(group_rows),all106_mean={k:v/106 for k,v in sums.items()},
        all_near_mean=total/106 if total is not None else None,
        share={k:v/total for k,v in sums.items()} if total else None,groups=group_rows,
        uid_positive_summed_mass={str(k):v for k,v in mass_by_uid.items()})

def heldout(a):
    # Complement the co-visible packets with the entire 39x3 physical 480 grid.
    # Compute independent upper bounds with no occluding Gaussians in each subset.
    source=(rays.GROWTH/'probes.py').read_text()
    fn,=[n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='project']
    text=ast.get_source_segment(source,fn)
    assert text.count('np.array([480,320])')==1
    ns=dict(np=np,Rotation=Rotation,defaultdict=defaultdict)
    exec(text.replace('np.array([480,320])','np.array([240,160])'),ns)
    import cv2
    cv2.setNumThreads(1)
    take=np.isin(a['root'],families)
    x=a['x'][take];s=np.exp(a['s'][take])/scale;q=a['q'][take];op=expit(a['op'][take])
    l=a['root'][take];u=a['uid'][take];w=np.isin(u,watch);new=a['birth'][take]>2000
    fields={'family':np.ones(len(l),bool),'watch':w,'post2k':new}
    totals=defaultdict(list);extra=[]
    for v in read(cfg['front3_views']):
        if v['raw']%5!=4:continue
        for k in ('valid','depth','instance'):assert sha(v[k])==v['input_sha256'][k]
        valid=cv2.imread(v['valid'],-1)>0
        o=cv2.imread(v['instance'],-1)
        with np.load(v['depth']) as z:d=z['depth']
        assert valid.shape==o.shape==d.shape==(320,480)
        keep=(d>0)&np.isfinite(d)&valid
        y,xpix=np.nonzero(keep);p=np.c_[xpix,y].astype(float)
        labels=np.isin(o[keep],cfg['dynamic_actor_ids'])
        pose=T@v['T_source_world_from_camera'];pose[:3,:3]/=scale
        K=np.array(v['K']);rot=pose[:3,:3]
        t=(x-pose[:3,3])@rot/scale
        ok=(t[:,2]>.2)&(t[:,2]<=10)&(op>=1./255)
        for name,which in fields.items():
            pick=np.flatnonzero(ok&which)
            if len(pick):
                mass,hits,co,att=ns['project'](p,d[keep],rot,s,q,op,l,u,K,pick,t[pick])
            else:att=np.zeros(len(p))
            for suffix,vals in [('',att),('_actor',att[labels])]:
                if not len(vals):continue
                row=dict(raw=v['raw'],camera=v['camera'],n=len(vals),hit=int((vals>0).sum()),above10=int((vals>.1).sum()),
                    average=float(vals.mean()),peak=float(vals.max()))
                totals[name+suffix].append(row)
    def summarize(rows):
        weights=np.array([v['n'] for v in rows])
        return dict(views=len(rows),rays=int(weights.sum()),affected_views=sum(v['hit']>0 for v in rows),
            hit=sum(v['hit'] for v in rows),above10=sum(v['above10'] for v in rows),
            mean_by_view=float(np.mean([v['average'] for v in rows])),
            mean_by_pixel=float(np.average([v['average'] for v in rows],weights=weights)),
            worst=max(rows,key=lambda v:v['average']) if any(v['hit'] for v in rows) else None)
    assert len(totals['family'])==117
    return {k:summarize(v) for k,v in totals.items()}

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['preview','final','later'])
    p.add_argument('--tag');p.add_argument('--step',type=int);opts=p.parse_args()
    if opts.mode=='preview':
        tag=None;step=2000;path=Z1
    else:
        side_gate();tag='Z05' if opts.mode=='final' else opts.tag
        assert tag and re.fullmatch(r'[a-zA-Z0-9_-]+',tag)
        step=5000 if opts.mode=='final' else opts.step
        assert step>=5000
        path=Path(read(G/'evaluation'/(tag+'.json'))['checkpoint'])
    dest=HERE/('z1_follow_'+(tag or 'Z02')+'.json')
    assert not dest.exists()
    base=load_state(Z1,2000)
    record=dict(script=sha(__file__),selection=MET['mask_sha'],selection_source=sha(PLAN/'manifest.json'),
        verified=sha(PLAN/'verified.json'),projection=sha(HERE/'global_eval.py'),pre=base['digest'],cpu_only=True)
    if opts.mode=='final':
        rolling=z5.parent/'rolling/step_004000.pt'
        if rolling.is_file() and not rolling.is_symlink():
            snapshot=load_state(rolling,4000)
            record['intermediate']=lineage(snapshot,base)
            del snapshot
    current=load_state(path,step) if tag else base
    record.update(snapshot=lineage(current,base),official=sample_groups(current,tag),broad=heldout(current))
    record['notes']=[
        'The actual z1 formal 2K mask was fixed before 5K. Only existing flagged UIDs could be blocked. Matching a family is deliberately broader and does not establish a parent edge.',
        'Birth steps in each root are [surviving new rows, those whose frozen t matches any selected UID of that same root]. Ordinary births include clones and splits. A matching timestamp is necessary for direct cloning but insufficient to identify the parent. Frozen t is shared within each 2K family. SGCM births are counted separately.',
        'At a snapshot ending on an ordinary densification event, a clone signature requires a UID in the clone prefix bounded by the last fresh sub-split-size row and a full raw parameter match to an older member of that family. Only this one event is tested. Missing UIDs can include split-parent retirement.',
        'Official 106 nonempty co-visible groups use the existing 960x640 packet denominator. At 2K the same families are isolated. At 5K the stored all-near record is checked and exact UID contributions are recomputed on all positive family packets.',
        'Broad sensitivity: 117 physical 480x320 holdout views; positive sparse depth at valid pixels, actor subset from original roster. Static centers within (0.2,min(10,Z/2)] meters. Each subset alone, yielding a conservative no-occluder bound on current alpha. These bounds are not additive, not a road-coverage or registration metric, and do not estimate retraining effects.']
    content=json.dumps(record,indent=1,allow_nan=False)
    with dest.open('x') as f:f.write(content+'\n')
    print(dest.name,sha(dest),flush=True)
    print('total',record['snapshot']['total'],flush=True)
    print('official',record['official'],flush=True)
    print('broad',record['broad'],flush=True)
if __name__=='__main__':main()
