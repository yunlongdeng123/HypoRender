"""Primary pair verification and optional reference to the longer checkpoints."""
from isolate import *
import numpy as np
import collections
import worker
def summarize(rows):
    out=dict(units=len(rows),frames=len(set(v['raw'] for v in rows)))
    for metric in ('mae','residual'):
        out[metric]=np.mean([r[metric] for r in rows],axis=0).tolist()
    valid=[r for r in rows if r['px'] is not None]
    if valid:
        ok=np.array([[v is not None for v in r['px']] for r in valid])
        z=[r['px'] for r in valid if None not in r['px']]
        out.update(eligible=len(valid),matched=ok.sum(0).tolist(),common=len(z))
        if z:out.update(mean=np.mean(z,axis=0).tolist(),p95=np.percentile(z,95,axis=0).tolist())
    return out
def historical(pair):
    f=A.parent/'s1_camera_steps_20261223/records/joint.json'
    prior=read(f)
    assert prior['routes']==['real','legacy','native','omni','fov','readout','pose']
    rows=[]
    for prev,b in zip(prior['rows'],pair['rows']):
        assert all(prev[key]==b[key] for key in ('raw','pair','actor','n'))
        row={k:b[k] for k in ('raw','actor','pair','n')}
        for k in ('mae','residual','px'):
            if b[k] is None:
                assert prev[k] is None
                row[k]=None
            else:
                assert prev[k][0]==b[k][0] and prev[k][4]==b[k][1]
                row[k]=prev[k][:5]+[b[k][2]]
        rows.append(row)
    assert len(rows)==len(prior['rows'])==127
    pools=collections.defaultdict(list)
    for r in rows:
        a=r['actor']
        typ='vehicle' if a!='static' else 'static'
        names={typ,typ+'_'+r['pair'],a}
        if a not in ('a19','static'):names.add('without_a19')
        if a not in ('a7','a19','static'):names.add('without_a19_a7')
        for k in names:pools[k].append(r)
    return dict(routes=['real','S1 5K','S1 35K','OmniRe 40K','FOV 5K','Road 5K'],
                sha=sha(f),groups={k:summarize(v) for k,v in pools.items()},rows=rows)
def training(root):
    job=root/'job'
    fov=W/'s1_ablate_20261223/fov'
    original=read(fov/'job/complete.json')
    info=read(job/'complete.json')
    assert info['draws']==original['draws']
    stages=('formal_R','formal_SH')
    baseline=[json.loads(v) for k in stages for v in (fov/'job'/k/'steps.jsonl').read_text().splitlines()]
    trial=[json.loads(v) for k in stages for v in (job/k/'steps.jsonl').read_text().splitlines()]
    assert len(trial)==len(baseline)==5000 and worker.trace(trial)==worker.trace(baseline)==original['draws']
    for key in ['capture_box_initialization.json']:
        a,b=[read(r/'job/formal_R'/key) for r in (fov,root)]
        xyz='native_xyz_max_abs_error_model_units'
        attr='retained_parameter_sha256'
        assert {k for k in a if a[k]!=b[k]}<={xyz,attr}
        assert set(a[attr])==set(b[attr]) and all(a[attr][k]==b[attr][k] for k in a[attr] if k!='xyz')
        bound=a[xyz]+b[xyz]
        assert bound<1.e-12 and a['kept_lineage_sha256']==b['kept_lineage_sha256']
        ply=[sha(f/'job/formal_R/input.ply') for f in (fov,root)]
        assert ply[0]==ply[1]
        initial_check=dict(ply=ply[0],fov=a,road=b,xyz_max_difference_bound_model_units=bound,
                           note='Triangle inequality against the same frozen seed coordinates before pruning. All other parameter groups and kept IDs match bytewise.')
    assert all(t['raw']%5!=4 and math.isfinite(t['loss']) for t in trial)
    bycamera={}
    for cam in CAMS:
        q=[t for t in trial if t['camera_name']==cam]
        n=np.array([t['stats'].get('road_added_pixels',0) for t in q])
        loss=np.array([t['stats'].get('road_added_l1',0) for t in q])
        assert (loss>=0).all() and np.isfinite(loss).all() and np.all(loss[n==0]==0)
        assert (n.sum()==0)==(cam==CAMS[0])
        active=[t for t in q if t['stats'].get('road_added_pixels',0)>0]
        def err(step):
            x=[t['stats'] for t in active if step<=t['step']<step+1000]
            return sum(t['road_added_l1'] for t in x)*153600*255/(.8*sum(t['road_added_pixels'] for t in x)) if x else None
        bycamera[cam]=dict(samples=len(q),n_active=len(active),active_views=len(set(t['raw'] for t in active)),pixels=int(n.sum()),
                   mae_by_thousand=[err(i) for i in range(1,5001,1000)])
    return dict(by_camera=bycamera,trace=worker.trace(trial),parent=original['sha256'],initial=initial_check,runs=[dict(static=int(x[-1]['static_points']),dynamic=int(x[-1]['dynamic_points'])) for x in (baseline,trial)])
def run():
    root,r=setup('road')
    out=A/'records'
    assert verify('road')==read(root/'job/identity.json')['build']
    data=read(root/'result.json')
    assert data['run']==read(root/'job/complete.json') and data['archive']==read(root/'archived.json')
    for filename,src in [('trial',root/'result.json'),('preflight',root/'preflight.json'),('build',root/'build.json')]:shutil.copyfile(src,out/(filename+'.json'))
    pair=read(out/'pair.json')
    five=read(out/'five_pair.json')
    assert [v['raw'] for v in five['rows']]==[v['raw'] for v in pair['rows'] if v['raw'] in (4,39,119,134,194)]
    for k,v in read(out/'gap_all.json')['groups'].items():
        camera,model=k.split('_')
        assert abs(five['visual'][camera][model]['psnr']-v['psnr'])<1e-7
    h=read(out/'history_pair.json')
    assert h['count']==60819 and h['frames']==78
    assert h['bindings'][1]['checkpoint']==data['run']['sha256']
    assert h['extra']['all_any']['sites']==h['count']
    for c in ['left','right']:
        for r in h['frame_records']:
            if r['view']!=c:continue
            v=next(q for q in pair['quality'] if q['raw']==r['raw'] and q['camera']=='CAM_FRONT_'+c.upper())
            np.testing.assert_allclose(-10*np.log10(np.array(r['total'])/255**2),v['psnr'],rtol=0,atol=1e-5)
    for x in read(out/'figures.json'):assert sha(D/'figures'/x['file'])==x['sha256']
    save(out/'extended.json',historical(pair))
    save(out/'optimization.json',training(root))
    save(out/'verified.json',dict(records={p.name:sha(p) for p in sorted(out.glob('*.json')) if p.stem!='verified'},
            sources={p.name:sha(p) for p in sorted(A.glob('*.py'))},seal=verify('road'),parent_commit='51633a2cdc430232ad513949c53c45d0e4595adc'))
    print('PASS',sha(out/'verified.json'))
if __name__=='__main__':run()
