"""Reproject training returns independently at both scales and test two kinds
of 2x2 aggregation. CPU only. The frozen four-frame inputs remain read-only."""
from support import (os, np, json, Path, io, Image, W, CAM, PINS, HERE, checked, sha,
                     count, project, repeat_median)
from collections import Counter
assert __debug__ and os.getpriority(os.PRIO_PROCESS,0)==19
FROZEN={
    'support.py':'364a0bb649f59fd94e8bec3659df7fa4f34074280bb7eb977d38435b47468701',
    'support.json':'9df00be89e65bc554af834dff8daf96cd1f1ff712084dc8f59eedee44fd54ca9',
    'README.md':'b067b59e336ed824d9c30a30d444e20c757188ddd46b4f65147853be5332a3d0'}
BANDS=('below_001m','001_to_05m','at_least_05m')
def ratio(a,b):
    return a/b if b else None

def query_counts(target,lo,hi,rebuilt):
    assert np.array_equal(lo,rebuilt)
    a=lo>0
    b=hi>0
    both=a&b
    tol=.15+.025*target
    ea=abs(lo-target)
    eb=abs(hi-target)
    return dict(query=len(target),hit480=count(a),hit960=count(b),lost=count(a&~b),
        gained=count(b&~a),paired=count(both),correct480=count(a&(ea<=tol)),
        correct960=count(b&(eb<=tol)),sum_error480=float(ea[a].sum()),
        sum_error960=float(eb[b].sum()),paired_error480=float(ea[both].sum()),
        paired_error960=float(eb[both].sum()))

def sample(i,v,scene,t,cal,road,tgt):
    row=v[i]
    key=f'{i:03}_{CAM}.npy'
    rec=tgt['rows'][key]
    def pose(j):
        C=np.array(v[j]['T_world_from_ego_exposure'])@cal['T_ego_from_camera']
        assert np.array_equal(C,v[j]['T_source_world_from_camera'])
        return C
    C=pose(i)
    shifts=[float(np.linalg.norm(C[:3,3]-pose(j)[:3,3])) for j in (i-5,i+5) if j in v]
    distance=max(shifts)
    motion=BANDS[int(distance>=.01)+int(distance>=.5)]
    p2txt=(W/'S1_front3_vehicle_box_only_20261210/inputs/calib'/f'0065{i:03}.txt').read_bytes()
    p2,=[x for x in p2txt.decode().splitlines() if x.startswith('P2:')]
    K=np.fromstring(p2[3:],sep=' ').reshape(3,4)[:,:3]
    sw,sh=cal['source_size']
    assert (sw,sh)==(1920,1280) and np.array_equal(row['K'],cal['K'])
    assert np.max(abs(K-np.diag([sw/480,sh/320,1])@cal['K']))<1e-8
    q=(scene-C[:3,3])@C[:3,:3]
    z=q[:,2]
    u,ok=project(q,np.diag([480/sw,320/sh,1])@K,480,320)
    h,ok2=project(q,np.diag([960/sw,640/sh,1])@K,960,640)
    assert np.array_equal(ok,ok2)
    used=ok&(abs(t-i)>=5)
    low=repeat_median(u,z,t,used,480,320)
    high=repeat_median(h,z,t,ok2&(abs(t-i)>=5),960,640)
    # Branch 1. Reduce the high-resolution support bits AFTER per-cell
    # repeat filtering. There is no unique optical depth defined by an OR.
    bins=(high.reshape(320,2,480,2)>0).sum(axis=(1,3)).ravel()
    # Branch 2. Return to all raw hits before same-frame dedup or median
    # filtering. Map each native 960 bin to its 2x2 parent. Recompute the
    # nearest per source raw and the across-raw median from scratch.
    parent=(h//960//2)*480+(h%960)//2
    mismapped=count((u!=parent)&ok)
    pooled=repeat_median(parent,z,t,ok2&(abs(t-i)>=5),480,320)
    diff=abs(pooled-low)
    delta=float(diff.max())
    assert mismapped==0 and not diff.any(),(i,mismapped,delta)
    mb=checked(Path(road['folder'])/key,road['masks'][key])
    mask=np.unpackbits(np.load(io.BytesIO(mb),allow_pickle=False)).astype(bool)
    lab=checked(row['instance'],row['input_sha256']['instance'])
    owner=np.asarray(Image.open(io.BytesIO(lab))).ravel()
    roi=mask&(owner==4)
    assert count(roi)==rec['mask']
    expected=checked(Path(tgt['folder'])/key,rec['sha'])
    old=np.load(io.BytesIO(expected),allow_pickle=False)
    for med in (low,pooled):
        ix=np.flatnonzero(roi&(med>0))
        pack=np.column_stack((ix,med[ix])).astype('f')
        assert len(ix)==rec['n'] and np.array_equal(pack,old),i
    # Same-frame raw road points in this fixed angular mask. Test each
    # point once at both native scales, including repeated projections.
    native_current=np.flatnonzero(ok&(t==i))
    idx=native_current[roi[u[native_current]]]
    stats=query_counts(z[idx],low[u[idx]],high[h[idx]],pooled[parent[idx]])
    a=roi&(low>0)
    b=roi&(bins>0)
    stat=dict(cells=count(roi),supported=count(a),repeated960=int(bins[roi].sum()),
        any_child=count(b),lost_any=count(a&~b),gained_any=count(b&~a),
        matched_any=count(a&b),rebuilt=count(roi&(pooled>0)),
        bins_tested=count(ok),projection_mismatch=mismapped,median_mismatch=count(diff))
    hist=np.bincount(bins[roi],minlength=5)
    return dict(raw=i,band=motion,displacement_m=distance,one_sided=len(shifts)==1,
        grid=stat,children=hist.tolist(),max_delta_m=delta,query=stats,P2_sha=sha(p2txt))

def verify_four(a,row):
    assert row['P2_sha']==a['P2_sha']
    assert row['grid']['supported']==a['exact480']
    assert row['grid']['cells']==a['grid480']['cells']
    assert row['grid']['repeated960']==a['grid960']['repeated']
    assert row['children']==a['children']
    for k in ('480','960'):
        assert row['query']['query']==a['query'+k]['query']
        assert row['query']['hit'+k]==a['query'+k]['covered']
        assert row['query']['correct'+k]==a['query'+k]['correct']
    for k in ('lost','gained'):
        assert row['query'][k]==a[k]

def summarize(rows):
    def combine(k):return {key:sum(r[k][key] for r in rows) for key in rows[0][k]}
    g,q=combine('grid'),combine('query')
    hist=np.sum([r['children'] for r in rows],axis=0).tolist()
    assert g['cells']==sum(hist) and g['repeated960']==sum(k*n for k,n in enumerate(hist))
    assert g['cells']-hist[0]==g['any_child']==g['matched_any']+g['gained_any']
    assert g['supported']==g['rebuilt']==g['matched_any']+g['lost_any']
    assert q['hit480']==q['paired']+q['lost'] and q['hit960']==q['paired']+q['gained']
    g.update(cells960=g['cells']*4,coverage480=g['supported']/g['cells'],
        coverage960=g['repeated960']/(4*g['cells']),coverage_any=g['any_child']/g['cells'],
        coverage_rebuilt=g['rebuilt']/g['cells'],per_frame_mean480=float(np.mean(
            [r['grid']['supported']/r['grid']['cells'] for r in rows])),
        per_frame_mean960=float(np.mean([r['grid']['repeated960']/(4*r['grid']['cells']) for r in rows])),
        children=hist,max_delta_m=max(r['max_delta_m'] for r in rows))
    query={k:q[k] for k in ('query','hit480','hit960','correct480','correct960','paired','lost','gained')}
    for k in ('480','960'):
        query['coverage'+k]=ratio(q['hit'+k],q['query'])
        query['own_mae_m_'+k]=ratio(q['sum_error'+k],q['hit'+k])
        query['paired_mae_m_'+k]=ratio(q['paired_error'+k],q['paired'])
        query['correct_rate'+k]=ratio(q['correct'+k],q['query'])
    query['rebuilt_480_exact']=True
    return dict(frames=len(rows),first=rows[0]['raw'],last=rows[-1]['raw'],
           one_sided=[r['raw'] for r in rows if r['one_sided']],grid=g,query=query)

def main():
    frozen={k:checked(HERE/k,h) for k,h in FROZEN.items()}
    preview={r['raw']:r for r in json.loads(frozen['support.json'])['rows']}
    inputs={}
    for p,h in PINS.items():
        b=checked(p,h)
        if p.suffix=='.json':inputs[p.name]=json.loads(b)
        if p.suffix=='.npz':
            with np.load(io.BytesIO(b),allow_pickle=False) as f:
                xyz,t=f['xyz'],f['raws']
    train={i for i in range(199) if i%5!=4}
    assert set(np.unique(t))==train and np.isfinite(xyz).all()
    v={x['raw']:x for x in inputs['views.json'] if x['camera']==CAM and x['raw'] in train}
    assert set(v)==train
    targets=inputs['targets.json']
    samples=sorted(r['raw'] for r in targets['rows'].values() if r['n']>0)
    assert len(samples)==108 and set(samples)<=train and set(preview)<=set(samples)
    results=[]
    for j,i in enumerate(samples):
        row=sample(i,v,xyz,t,inputs['calibration.json'][CAM],inputs['road.json'],targets)
        if i in preview:verify_four(preview[i],row)
        results.append(row)
        if (j+1)%18==0:print('verified',j+1,i,flush=True)
    groups={'all':summarize(results)}
    for k in BANDS:
        groups[k]=summarize([r for r in results if r['band']==k])
    assert groups['all']['grid']['supported']==1198796==targets['totals']['n']
    assert groups['all']['grid']['cells']==1420930==targets['totals']['mask']
    out=dict(status='VERIFIED_TRAINING_SUPPORT_ONLY',source_sha=sha(Path(__file__).read_bytes()),
        frozen=FROZEN,pins={str(k):h for k,h in PINS.items()},camera=CAM,training_frames=len(train),
        returns=len(t),active=len(samples),replay=sorted(preview),step_updates=0,
        displacement='Maximum camera-centre Euclidean distance from raw to available raw +/- 5 in metres.',
        bins_m=['[0,0.01)','[0.01,0.5)','[0.5,+inf)'],
        region='Original 480 right road inside a3 box. 960 children counted in same angular bin.',
        support='160 training raws. Hold out +/-4 raws. Nearest per source raw then median and minimum five-frame support span.',
        any_child='One or more of four children has its own repeated median. No depth defined by this boolean test.',
        rebuilt='Pool projected 960 raw returns by 2x2 parent before per-raw nearest selection. Recompute median and temporal support.',
        query='Static road returns at the target raw from the front or right training pool. Counted per 3D point with no new visibility filter.',
        mae='Absolute optical-Z error in metres on own supported queries or their pair intersection. Rebuilt values match 480 exactly.',
        groups=groups,raw=[dict(raw=r['raw'],band=r['band'],distance_m=r['displacement_m'],
            one_sided=r['one_sided'],P2_sha=r['P2_sha'],cells=r['grid']['cells'],n480=r['grid']['supported'],
            n960=r['grid']['repeated960'],any_child=r['grid']['any_child'],queries=r['query']['query'],
            q480=r['query']['hit480'],q960=r['query']['hit960']) for r in results])
    for k,h in FROZEN.items():checked(HERE/k,h)
    text=json.dumps(out,allow_nan=False,indent=1)+'\n'
    (HERE/'full_support.json').write_text(text)
    print('PASS',sha(text.encode()),len(text))
if __name__=='__main__':main()
