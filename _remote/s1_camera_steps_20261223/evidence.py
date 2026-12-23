"""Recheck draws, grid access, frozen outputs and archive records. Only JSON leaves the host."""
from isolate import *
import collections,numpy as np
def package(name):
    root,r=setup(name)
    job=root/'job'
    out=A/'records'
    out.mkdir(exist_ok=True)
    assert sha(root/'build.json')==verify(name)
    proof=read(root/'result.json')
    run=proof['run']
    assert run['training_updates']==5000 and run['draws']==read(W/'s1_ablate_20261223/fov/job/complete.json')['draws']
    assert run['hardware']['build']==verify(name)==read(root/'cp.json')['build']==read(root/'preflight.json')['build']
    assert run['smoke']['cuda']>=600 and run['evaluation']['views']==117
    assert run['smoke']['evaluation']['views']==18
    assert sha(root/'score_pred/summary.json')==proof['scores']['pred']
    assert sha(job/'complete.json')==proof['release']['worker']
    assert run['evaluation']['probe']['delete_a9']>0
    assert run['evaluation']['probe']['composition_mae']<1.e-5
    assert read(root/'build.json')['changed_config']=={}
    assert read(root/'build.json')['changed_source']==['base_code/grid_seal.py','code/rendering.py']
    assert read(r/'config_C.json')['neg_fov']
    prev=W/'s1_ablate_20261223/fov/job'
    def steps(job):
        for part in ('formal_R','formal_SH'):
            for s in (job/part/'steps.jsonl').read_text().splitlines():yield json.loads(s)
    rows=list(steps(job))
    assert len(rows)==5000
    for i,(a,b) in enumerate(zip(rows,steps(prev),strict=True),1):
        assert a['step']==i and a['raw']%5!=4 and math.isfinite(a['loss'])
        assert a['shadow_active']==(i>=4000)
        assert all(a[k]==b[k] for k in ['step','raw','camera_name','time_shift','observation_id'])
    cams=collections.Counter(a['camera_name'] for a in rows)
    front=set(a['raw'] for a in rows if a['camera_name']==CAMS[0])
    assert front==set(i for i in range(199) if i%5!=4)
    sys.path.insert(0,str(r/'base_code'))
    if 'grid_seal' in sys.modules:del sys.modules['grid_seal']
    from grid_seal import GRIDS
    assert len(GRIDS)==160
    for i in front:
        file=r/f'front_grid/{i:03}.npy'
        assert sha(file)==GRIDS[file.name]
    archive=proof['archive']
    dest=Path(archive['dir'])
    for k,expect in archive['files'].items():
        assert (dest/k).stat().st_size==expect['bytes'] and sha(root/k)==expect['sha256']
    dist=[read(z)['max_abs'] for z in (root/'loader').glob('*.json')]
    assert len(dist)==7 and max(dist)<1.e-9
    res=dict(name=name,front_times=len(front),all_views=len({r['observation_id'] for r in rows}),sample_by_camera=cams,
        steps_matched=len(rows),holdout_draws=0,legacy_raster_retained=True,grid_hashes=len(GRIDS),
        loader_max=max(dist),restores=len(dist),files=len(archive['files']),cloud_bytes=archive['total'],
        smoke_updates=run['smoke']['updates'],formal_updates=run['training_updates'],
        smoke_cuda=run['smoke']['cuda']+run['smoke']['replay_cuda'],formal_cuda=run['formal_cuda'],
        sha256=run['sha256'],gpu_boot=run['hardware']['boot'],release=proof['release']['checked_at'],
        train_gpu=run['hardware']['gpu'],peak_mib=max(v['memory_peak_mib'] for v in rows))
    for key in ['build','cp','intervention','preflight','result','score_pred/summary','shared_cache']:
        f=root/(key+'.json')
        assert f.stat().st_size<100000
        shutil.copyfile(f,out/(name+'-'+f.name))
    save(out/f'{name}-audit.json',res)
    print(res)
if __name__=='__main__':
    assert not Path('/dev/nvidia0').exists()
    for name in sys.argv[1:]:package(name)
