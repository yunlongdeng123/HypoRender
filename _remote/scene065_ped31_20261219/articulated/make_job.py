"""Build a new scene-065 runtime from the verified lean job, without importing a run."""
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

A = Path(__file__).resolve().parent
BASE = A.parent / 'scene065_ped31_20261219_lean'
PIN = '9f8486cda585b19432229955af0602431a386965ed9fcc513dbaf3de784de238'
TIMELINE = '8bb9b7a114421ff8093a97343d0270d8e059d263645078157581b348b4774a3a'
CLOCK = 'runtime/inputs/explicit_timeline.json'


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def replace(p, source, target, count=1):
    data = p.read_text()
    if data.count(source) != count:
        raise ValueError((p, source, data.count(source)))
    p.write_text(data.replace(source, target))


def create(name):
    if not re.fullmatch('scene065_articulated31_r[0-9]+', name) or not __debug__:
        raise ValueError(name)
    q = A.parent / name
    manifest = read(BASE/'runtime/manifest.json')
    index = manifest['files']
    assert hashlib.sha256(json.dumps(index, sort_keys=True).encode()).hexdigest() == PIN
    assert all(sha(BASE/p) == sig for p, sig in index.items())
    assert sha(BASE/CLOCK) == TIMELINE
    for n in (4, 17):
        probe = read(A/f'probe{n}/metrics.json')
        assert probe['rendered'] == n and probe['engineering_ok'] and not probe['heldout_backwards']
        assert probe['actor_sha256'] == sha(A/'actor.py') and probe['probe_sha256'] == sha(A/'probe.py')
        assert probe['rig_sha256'] == sha(A/f'fit{n}/rig.npz')
    fit = read(A/'fitall/metrics.json')
    assert fit['heldout_inputs'] == 0 and fit['rig_sha'] == sha(A/'fitall/rig.npz')
    assert fit['rig_code_sha'] == sha(A/'rig.py') and fit['script_sha'] == sha(A/'fit_pose.py')
    q.mkdir()
    for d in ('checks', 'runs', 'runtime/tmp', 'runtime/coordination'):
        (q/d).mkdir(parents=True)
    for p in [*index, CLOCK]:
        path = q/p
        path.parent.mkdir(parents=True, exist_ok=True)
        if p.endswith(('.npz', '.ply')):
            path.symlink_to((BASE/p).resolve(strict=True))
        else:
            shutil.copyfile(BASE/p, path)
    for p in ['runtime/cache'] + ['runtime/inputs/'+d for d in
            'calib dynamic_image dynamic_masks image mask pose sky timestamp velodyne'.split()]:
        (q/p).symlink_to((BASE/p).resolve(strict=True))
    (q/'core/person.py').rename(q/'core/observed.py')
    for src, dst in [('actor.py','core/person.py'),('rig.py','core/rig.py'),
                     ('fitall/rig.npz','observations/rig.npz'),('make_job.py','core/make_job.py')]:
        shutil.copyfile(A/src,q/dst)
    replace(q/'runtime/config_C.json', str(BASE), str(q), 4)
    renderer = q/'runtime/code/rendering.py'
    # Every original Gaussian carries a one-hot owner, including static. Pedestrian
    # rows use the residual channel to retain the native 24-channel raster kernel.
    replace(renderer, 'owners=tag.argmax(1)',
            'owners=tag.argmax(1).masked_fill(tag.sum(1)==0,-31)', 2)
    replace(renderer, 'if owner==-2:select=', 'if owner==1031:select=owners==-31\n            elif owner==-2:select=')
    replace(renderer, "('static',owners==0)", "('static',owners==0),('ped31',owners==-31)")
    replace(renderer, "('other',(owners!=0)", "('other',(owners>0)")
    specpath = q/'core/spec.py'
    for path, count in [(specpath, 1),(q/'runtime/code/checkpoint.py', 2)]:
        replace(path,'s1.person31.v1','s1.person31.articulated.v1',count)
    replace(specpath,"'observations/metrics.json',","'observations/rig.npz','runtime/inputs/explicit_timeline.json','observations/metrics.json',")
    replace(specpath,"inherited_updates=0,","inherited_updates=0,model='joint24_lbs_deformable',rig_sha=sha(ROOT/'observations/rig.npz'),")
    cpu = q/'cpu_check.py'
    replace(cpu, '    person=Person(trans,', '''    from core.person import velocity_context
    person=Person(trans,''')
    replace(cpu, '    init=io.BytesIO()', '''    for r in person.active:
        left,right=velocity_context(person.active,r)
        assert left<=r<=right and all(i%5!=4 for i in (left,right))
    assert all(r in person.support for k in ('four','holdout','sequence','edge','edge_val','edge_clip')
               for r in STAGES[k])
    init=io.BytesIO()''')
    replace(cpu, 'owner_tag=saved,', 'owner_tag=saved,canonical_points=len(person.rest),')
    replace(cpu, '''            result['pixel_hits']=int((e['support'][idx[inside,1],idx[inside,0]]>0).sum())
            assert result['pixel_hits']>=.95*len(idx)''', '''            assert inside.any()
            result['canonical_hits']=int((e['support'][idx[inside,1],idx[inside,0]]>0).sum())
            # The original LiDAR projection guard applies to measurements, not skin vertices.
            lo,hi=person.ranges[r]
            T=person.affine(r)
            seed=person.base[lo:hi]@T[:,:3].T+T[:,3]
            z=torch.cat((seed,torch.ones_like(seed[:,:1])),1)@cam.full_proj_transform
            uv=((z[:,:2]/z[:,3:].clamp_min(1e-8)+1)*z.new_tensor([240,160])-.5).round().long()
            valid=(z[:,3]>0)&(uv>=0).all(1)&(uv<uv.new_tensor([480,320])).all(1)
            result['pixel_hits']=int((e['support'][uv[valid,1],uv[valid,0]]>0).sum())
            assert result['pixel_hits']>=.95*len(seed)''')
    replace(cpu, 'a=c[:,7].mean().expand','a=(c[:,9].mean()+.01*c[:,6:9].mean()+.01*c[:,10:].mean()+.01*x.mean()).expand')
    sys.path.insert(0,str(q))
    from core import spec
    assert spec.ROOT == q
    protocol = q/'runtime/protocol.json'
    data = read(protocol)
    data['pedestrian'] = spec.spec()
    protocol.write_text(json.dumps(data,indent=2))
    summary = spec.seal()
    assert spec.verify() == summary['binding']
    record = dict(runtime=str(q), source_binding=PIN, files=summary['files'],
                  binding=summary['binding'], rig=fit['rig_sha'], actor=sha(A/'actor.py'),
                  receipts={k:sha(A/k/'metrics.json') for k in ('fitall','probe4','probe17')})
    (q/'checks/build.json').write_text(json.dumps(record,indent=2))
    print(json.dumps(record))


if __name__ == '__main__':
    create(sys.argv[1])
