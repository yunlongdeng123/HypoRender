"""Install active D supervision into a separate coordinated runtime, after the scene layer."""
from target_paths import *
import ast
MED_SRC='081b73956d77ea9b28365b2cfb5875912fb7794aeab467a0cc7841286910cae3'
OLD_SHADOW='68623b6ae247ed8e7f0c3ea52be97b757b33f881480fc1d695bf3d8b3708c009'
MED=O/'records/targets.json'
SHADOW=O/'evidence/shadow_evidence.json'
def verified():
    offsets()
    check(S/'views.json',VIEWS)
    for name,p,source in [('median',MED,'median.py'),('shadow',SHADOW,'shadow.py')]:
        r=read(HERE/'records'/(name+'.json'))
        assert r['status']=='PASS' and sha(p)==r['manifest'] and r['source']==sha(HERE/source)
        manifest=read(p)
        assert manifest['offsets']==OFF and manifest['views']==VIEWS and manifest['source']==r['source']
    spec=read(MED)
    assert spec['train_only'] and Path(spec['folder'])==O/'median_targets'
    assert set(q['raw'] for q in spec['rows'].values())==set(TRAIN)
    for key,v in spec['rows'].items():check(O/'median_targets'/key,v['sha'])
    proof=read(SHADOW)
    assert proof['training_frames']==TRAIN and not proof['validation_RGB_used']
    assert len(proof['asset_sha256'])==200
    for key,h in proof['input_sha256'].items():check(key,h)
    for key,h in proof['asset_sha256'].items():check(O/key,h)
    return spec,proof
def recipe():
    src=check(D/'code/median_depth.py',MED_SRC).read_text()
    old=str(OLDER/'s1_directed_split_20261226')
    prior=read(MED)['base']
    assert src.count(old)==src.count(prior)==1
    new=src.replace(old,str(O)).replace(prior,sha(MED))
    ast.parse(new)
    return new.encode()
def replace_checked(p,data,previous,original):
    assert p.resolve()==p and p.is_file() and p.stat().st_nlink==1 and not p.samefile(original)
    if p.read_bytes()==data:return
    check(p,previous)
    temp=p.with_name(p.name+'.pending.'+str(os.getpid()))
    with temp.open('xb') as stream:stream.write(data)
    os.replace(temp,p)
    assert p.read_bytes()==data
def install(runtime:Path):
    r=Path(runtime)
    assert r==r.resolve()==COORD/'D/runtime'
    for name in ('cache','evidence','code','base_code'):
        assert (r/name).resolve()==r/name and (r/name).is_dir()
    assert (r/'inputs/s1_dz.json').samefile(S/'offsets.json')
    cfg=read(r/'config_C.json')
    assert Path(cfg['editable_observations'])==S/'observations' and cfg['front3_views_sha256']==VIEWS
    assert (r/'cache/road_map.npz').samefile(S/'cache/road_map.npz')
    for i in range(199):
        p=f'cache/camera_{i:03}.npz'
        assert (r/p).samefile(S/p)
        if i in TRAIN:
            p=f'cache/road_target_{i:03}.npz'
            assert (r/p).samefile(S/p)
    cred=(r/'base_code/confidence.py').read_text()
    assert 'bank.base_pose_for(camera)' in cred and 'self.bank.pose_for(camera)' in cred
    assert sha(r/'base_code/pair_witness.py')==sha(D/'base_code/pair_witness.py')
    for name in ('train.py','road_masks.py','surface_loss.py','route.py'):
        assert sha(r/'code'/name)==sha(D/'code'/name)
    assert sha(r/'evidence/actor_roster.json')==sha(D/'evidence/actor_roster.json')
    spec,proof=verified()
    for name in ('shadow_reference.npz','shadow_domains'):
        p=r/'cache'/name
        src=O/'cache'/name
        assert src.resolve()==src
        if not p.is_symlink():p.symlink_to(src,target_is_directory=src.is_dir())
        assert p.is_symlink() and p.samefile(src)
    assert not (r/'cache/shadow_targets').exists()
    replace_checked(r/'code/median_depth.py',recipe(),MED_SRC,D/'code/median_depth.py')
    replace_checked(r/'evidence/shadow_evidence.json',SHADOW.read_bytes(),OLD_SHADOW,D/'evidence/shadow_evidence.json')
    print('targets: median',len(spec['rows']),spec['totals']['n'],'domain assets',len(proof['asset_sha256']),sha(SHADOW))
def cpu_check():
    cpu()
    import torch,numpy as np
    torch.set_num_threads(1)
    spec,proof=verified()
    ns=dict(__file__=str(D/'code/median_depth.py'))
    exec(compile(recipe(),ns['__file__'],'exec'),ns)
    assert sum(len(ns['data'](i)[0]) for i in TRAIN)==spec['totals']['n']
    for i in range(4,199,5):
        try:ns['data'](i)
        except ValueError:continue
        raise AssertionError('held view accepted')
    assert not torch.cuda.is_initialized()
    print('PASS: 160 training targets, 39 holdout rejections, 199 coordinate-aware shadow domains')
if __name__=='__main__':cpu_check()

