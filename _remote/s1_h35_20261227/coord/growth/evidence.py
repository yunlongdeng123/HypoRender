"""Training-only D02 risk screen. No new renders, models, or optimizer changes."""
from probes import *
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist
import ast
source=Q/'s1_nearfield_20261227/lidar/score.py'
cross=B/'clone/cross.py'
for path,names in [(source,{'slabs','screen','test_slabs'}),(cross,{'scan'})]:
    nodes=[node for node in ast.parse(path.read_text()).body if isinstance(node,ast.FunctionDef) and node.name in names]
    assert len(nodes)==len(names)
    exec(compile(ast.Module(nodes,[]),str(path),'exec'))
def seeds():
    with np.load(cfg['capture_box_mask']) as m:
        pt=world(m['xyz_model']);eligible=~m['remove']
    cap=read(cfg['capture_box_receipt'])
    n=cap['ordinary_before'];total=len(pt)
    with np.load(Z/'seeds.npz') as s:
        ids=s['ids']
        assert np.array_equal(ids,np.flatnonzero(eligible[:n]))
        assert np.max(abs(s['xyz']-pt[ids]))<1e-6
        raw=np.full(total,-1,int);raw[ids]=s['raw']
        groups={}
        for label,k in [('core',s['road_core']&~s['pole']),('pole',s['pole']),
                        ('road',s['road_flag']&~s['pole']),('unique',s['unique'])]:
            a=np.zeros(total,bool);a[ids]=k;groups[label]=a
    mapping=read(R/'evidence/road_initialization_latest.json')
    sup=np.array(mapping['road_ids'])
    assert len(sup)==total-n
    with np.load(R/'cache/road_map.npz') as road:
        np.testing.assert_allclose(world(road['xyz'][sup]),pt[n:],rtol=0,atol=1e-6)
        raw[n:]=road['source_raw'][sup]
    groups['supplement']=np.arange(total)>=n
    groups['protected']=groups['pole']|groups['supplement']
    groups['unique'][n:]=True
    assert np.all((raw[eligible]>=0)&(raw[eligible]%5!=4))
    return pt,eligible,raw,groups

def main():
    test_slabs()
    start=time.monotonic()
    pt,eligible,raw,group=seeds()
    meta=read(N/'lidar/sweeps.json')
    times=np.array([v['raw'] for v in meta['frames']])
    assert set(times)=={i for i in range(199) if i%5!=4}
    anchor=np.array(meta['anchor'])
    with np.load(N/'D02.npz') as state:
        lineage=state['lineage'];uid=state['uid']
        xyz=world(state['xyz']);scale=np.exp(state['sd']).max(1)/fac
        born=state['birth']
    # Spatial criterion uses only a current centre and its own original height. Mark all tested
    # supplementary seeds as protected irrespective of the diagnostic. No heldout ray is read.
    dz=xyz[:,2]-pt[lineage,2]
    risk=(group['core']|group['supplement'])[lineage]&(dz>cfg['sgcm_dr_m'])
    np.random.seed(6527)
    tests={'road':group['core'][lineage]&(np.abs(dz)<.1),'pole':group['pole'][lineage]&(np.abs(dz)<.1)}
    idx=[np.flatnonzero(risk)]
    for name in tests:
        avail=np.flatnonzero(tests[name])
        idx.append(np.random.choice(avail,min(len(avail),256),replace=False))
    idx=np.concatenate(idx)
    root=lineage[idx];n=len(root);pos=xyz[idx]-anchor;raw0=raw[root]
    select=np.array([risk[idx]&group['core'][root],risk[idx]&group['supplement'][root],
        tests['road'][idx],tests['pole'][idx]])
    assert np.all(select.sum(0)==1)
    print('cohorts',select.sum(1),flush=True)
    off=read(B/'clone/space.json')['offset_m']
    offsets=np.zeros(199);offsets[times]=[off[str(i)] for i in times]
    # Sensitivity only: carry the family displacement with its source raw shift.
    # p_i' - o_j' = p_i - o_j - dz_i + dz_j. No change to learned tensors.
    corrected=pos.copy();corrected[:,2]-=offsets[raw0]
    beam=[];orig=[];near=[];column=[]
    for j,m in enumerate(meta['frames']):
        t=m['raw'];path=N/'lidar/top'/f'{t:03d}.npz'
        assert sha(path)==m['sha']
        query=np.vstack([pos,corrected]);query[n:,2]+=offsets[t]
        tally,org=scan(path,query)
        beam.append(tally);orig.append(org)
        with np.load(path) as a:
            o=a['origin'].astype(float);u=a['unit'].astype(float);u/=np.linalg.norm(u,axis=1,keepdims=True)
            ends=np.concatenate([o[b>0]+u[b>0]*b[b>0,None] for b in (a['r'],a['r2'])])
        near.append(cKDTree(ends).query(query,k=1,workers=1)[0])
        ratio=np.array([1.,1.,3.])
        column.append(cKDTree(ends/ratio).query(query/ratio,k=1,workers=1)[0])
        if j%20==0:print('scan',j,round(time.monotonic()-start,1),flush=True)
    beam=np.stack(beam);org=np.array(orig);near=np.stack(near);column=np.stack(column)
    valid=np.abs(times[:,None]-raw0)>=5
    count=np.where(np.tile(valid,(1,2)),beam,0)
    org2=org.copy();org2[:,2]-=offsets[times]
    same=screen(count[:,:n],pos,org)[0];other=screen(count[:,n:],corrected,org2)[0]
    # All first or second returns, including excluded capture times, can veto.
    minnear=near.reshape(len(times),2,n).min((0,1))
    mincol=column.reshape(len(times),2,n).min((0,1))
    veto=(minnear<=.15)|(mincol<=.12)
    strict=(minnear<=.15+3*scale[idx])|(mincol<=.12+2*scale[idx])
    pass0=same&other&~veto&group['unique'][root]
    strict0=same&other&~strict&group['unique'][root]
    def counts(keep):
        def pair(m):
            flags=m&keep
            return dict(n=int(flags.sum()),roots=int(len(np.unique(root[flags]))),new_on_step=int((flags&(born[idx]==2000)).sum()))
        return {k:pair(v) for k,v in dict(all=np.ones(n,bool),raw=same,adjusted=other,both=same&other,
            near_or_column_veto=veto,center_evidence=pass0,expanded_veto_evidence=strict0).items()}
    ans=dict(algorithm=sha(__file__),source_sha={str(p):sha(p) for p in [source,cross,N/'D02.npz',Z/'seeds.npz',B/'clone/space.json',N/'lidar/sweeps.json']},
        method='D02 descendants above source by >0.50m in road-core (9x9, no pole/light/sign) or supplemental source. TOP first-valid train beam crossing 6 cm cylinder before first return and expanded OBB, +40 cm margin, [2.5,35]m, raw gap>=5. Require >=12 beams, >=4 frames with >=2, >=3 half-metre origin bins, >=3m baseline, >=15deg spread, in BOTH original and source-offset sensitivity geometry. Veto any first/second return <=15 cm center or <=12 cm in z/3 space under either geometry; strict variant adds 3 and 2 max-axis sigmas respectively to veto distances, same fixed center crossing rule. Keep only unambiguous capture origin. Supplemental and pole controls never targeted. No actual intervention.',
        cohorts={k:counts(v) for k,v in zip(['core_lift','supplement_lift','road_control','pole_control'],select)},
        sample_seed=6527,train_frames=len(times),backing='D02 centre snapshot; source-offset sensitivity is approximate for a trained centre.',
        core_roots={})
    for k in np.unique(root[select[0]]):
        mask=select[0]&(root==k)
        ans['core_roots'][str(k)]={a:v['n'] for a,v in counts(mask).items()}
        ans['core_roots'][str(k)]['born2000_center_evidence']=int((mask&pass0&(born[idx]==2000)).sum())
    save('evidence.json',ans)
    for name,data in ans['cohorts'].items():print(name,data,flush=True)
    for k in [394304,408900,149140,220120]:print(k,ans['core_roots'].get(str(k)))
if __name__=='__main__':main()
