"""Package the single shared time-indexed world translation on a clean D runtime."""
from pathlib import Path
import os,sys,json,hashlib,shutil,importlib.util,ast
A=Path(__file__).resolve().parent
I=A.parent/'init'
sys.path.insert(0,str(I))
import initlib as base
W=base.W
J=W/A.parent.name/'coord'
R=J/'D/runtime'
old=base.R
sha,read,save=base.sha,base.read,base.save
def make():
    # No copy of any trained state. Build a fresh code / evidence layout.
    assert sha(base.D/'build.json')==base.BUILD
    pins=read(base.D/'build.json')['files']
    assert not R.exists()
    assert J.resolve()==J and J.is_relative_to(W)
    for k in ['inputs','cache','evidence']:
        (R/k).mkdir(parents=True,exist_ok=True)
    for rel,pin in pins.items():
        assert sha(old/rel)==pin
        if rel.startswith('inputs/'): continue
        assert rel.startswith(('code/','base_code/','engine/','evidence/')) or rel in ['protocol.json','config_C.json']
        dst=R/rel
        dst.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(old/rel,dst)
        assert not dst.samefile(old/rel)
    cfg=read(old/'config_C.json')
    cfg.update(source_path=str(R/'inputs'),editable_root=str(R/'evidence'),editable_contract=str(R/'protocol.json'))
    save(R/'config_C.json',cfg)
    save(J/'D/initial.json',dict(parent=base.BUILD,source=sha(__file__),pinned=len(pins)))
    print(len(pins),R)
def install(k):
    assert k in ('scene','targets')
    assert (J/'D/initial.json').is_file()
    if k=='targets':assert (J/'D/scene.json').is_file()
    for p in [R,R/'inputs',R/'cache',R/'evidence']:assert p.resolve()==p
    src=A/k/'install.py'
    sys.path.insert(0,str(src.parent))
    spec=importlib.util.spec_from_file_location('install_'+k,src)
    m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m
    spec.loader.exec_module(m)
    m.install(R)
    save(J/'D'/(k+'.json'),dict(source=sha(src),installed=str(R)))
def pins():
    assert R.resolve()==R and (J/'D/targets.json').is_file()
    prev=read(base.D/'build.json')['files']
    for k,v in prev.items():assert sha(old/k)==v,k
    cfg=read(R/'config_C.json')
    baseline=read(old/'config_C.json')
    keys=sorted(k for k in set(cfg)|set(baseline) if cfg.get(k)!=baseline.get(k))
    assert set(keys)=={'source_path','editable_root','editable_contract','editable_observations','front3_views','capture_box_mask','capture_box_receipt','front3_views_sha256'},keys
    assert sha(R/'inputs/transform_matrix.txt')==sha(old/'inputs/transform_matrix.txt')
    assert sha(R/'protocol.json')==sha(old/'protocol.json')
    assert sha(cfg['front3_views'])==cfg['front3_views_sha256']
    for k in set(keys)-{'front3_views_sha256'}:
        p=Path(cfg[k]);assert p.exists() and p.resolve().is_relative_to(J),p
    assert sha(cfg['capture_box_mask'])==read(cfg['capture_box_receipt'])['native_mask_sha256']
    paths=[p for n in ['code','engine','base_code'] for p in (R/n).rglob('*.py')]
    paths.extend(R/z for z in ('config_C.json','protocol.json','evidence/shadow_evidence.json','evidence/actor_roster.json','inputs/transform_matrix.txt'))
    for p in paths:
        if p.suffix=='.py':ast.parse(p.read_text())
    ids={str(p.relative_to(R)):sha(p) for p in paths}
    diff=sorted(k for k,v in ids.items() if prev.get(k)!=v)
    assert not set(prev)-set(ids)
    for f in ('code/train.py','code/route.py','code/surface_loss.py','code/checkpoint.py','code/models.py','code/capture_box_init.py','engine/scene/gaussian_model.py'):
        assert ids[f]==prev[f],f
    refs=[Path(cfg[k]) for k in ('front3_views','capture_box_mask','capture_box_receipt')]
    refs.extend([R/'cache/road_map.npz',R/'cache/shadow_reference.npz',J/'scene/offsets.json',A.parent/'clone/space.json'])
    assert all(p.is_file() for p in refs)
    out=dict(base=base.BUILD,source=sha(__file__),files=ids,change=diff,cfg=keys,refs={str(p):sha(p) for p in refs})
    return out
if __name__=='__main__':
    k=sys.argv[1]
    if k=='make':make()
    elif k in ('targets','scene'):install(k)
    elif k=='bind':
        m=pins();save(J/'D/build.json',m)
        save(A/'changes.json',{k:m[k] for k in ('base','change','cfg','refs')})
        print(m['change'])
    else:raise SystemExit('specify stage')

