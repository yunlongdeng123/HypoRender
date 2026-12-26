"""Build an independent copy of old S1. No changes to archived runs."""
import sys,hashlib,json,os,math,shutil,subprocess
from pathlib import Path
A=Path(__file__).resolve().parent
U=A.parent/'s1_unified_20261223'
sys.path.insert(0,str(U))
import launch065 as L
from assemble import B,PY,W,sha,read,save
D=W/A.name
O=W/U.name
CAMS=('CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT')
def setup(name):
    assert name=='road'
    root=D/name
    L.R=root/'runtime'
    L.D=D
    return root,L.R

def inputs():
    pin=B/'checks/front3_contract.json'
    assert sha(pin)=='1fc45a3740df8af7f91ce537af4865ba6033dde231caf64533c32b2054d61ce6'
    contract=read(pin)
    assert contract['seed']==0
    for f,h in contract['source_sha256'].items():
        assert sha(B/f)==h,f
    args=read(B/'config_C.json')
    assert args['seed']==0 and args['position_lr_max_steps']==30000 and args['neg_fov']
    assert sha(Path(args['front3_views']))==args['front3_views_sha256']
    assert len(read(Path(args['front3_views'])))==597
    assert all((B/'cache'/s).is_file() for s in ('shadow_reference.npz','road_map.npz'))
    for i in range(199):
        assert (B/f'cache/camera_{i:03}.npz').is_file()
        if i%5!=4:
            for key in ['road_target_{:03}.npz','shadow_targets/{:03}.npz','shadow_domains/{:03}.npz']:
                assert (B/'cache'/key.format(i)).is_file(),(i,key)
    return args
def create(name):
    root,r=setup(name)
    src=inputs()
    assert not (root/'job').exists()
    r.mkdir(parents=True,exist_ok=True)
    def copy(x):
        path=r/x
        path.parent.mkdir(exist_ok=True,parents=True)
        assert not path.is_symlink()
        shutil.copyfile(B/x,path)
    for folder in ('base_code','code','engine'):
        for file in (B/folder).rglob('*.py'):copy(file.relative_to(B))
    for x in ('protocol.json','evidence/actor_roster.json','evidence/shadow_evidence.json'):copy(x)
    (r/'inputs').mkdir(exist_ok=True)
    for p in [B/'cache',*(B/'inputs').iterdir()]:
        rel=p.relative_to(B)
        if p.is_dir():
            q=r/rel
            if not q.exists():q.symlink_to(p.resolve(),target_is_directory=True)
            assert q.resolve()==p.resolve()
        else:copy(rel)
    args=dict(src,source_path=str(r/'inputs'),editable_root=str(r/'evidence'),editable_contract=str(r/'protocol.json'))
    args['neg_fov']=False
    ref=read(W/'s1_ablate_20261223/fov/runtime/config_C.json')
    assert set(args)==set(ref) and all(ref[k]==args[k] for k in args if k not in ('source_path','editable_root','editable_contract'))
    shutil.copyfile(A.parent/'s1_side_audit_20261225/road_rgb.py',r/'code/road_rgb.py')
    shutil.copyfile(A/'road_masks.py',r/'code/road_masks.py')
    K=A.parent/'s1_directed_split_20261226'
    assert sha(K/'records/targets.json')=='4f03c1c7a46de0f10c5ff48c0edac7b58691a7c627f6bade5a8d20f61a7ce1e9'
    overlay=read(K/'records/overlay.json')['candidate']
    for k,h in overlay['files'].items():assert sha(Path(overlay['folder'])/k)==h
    shutil.copyfile(K/'median_depth.py',r/'code/median_depth.py')
    assert sha(r/'code/median_depth.py')==overlay['files']['median_depth.py']
    shutil.copyfile(A/'compact_io.py',r/'code/compact_io.py')
    assert sha(A/'compact_io.py')==read(A/'records/loader.json')['adapter']
    path=r/'code/train.py'
    original=path.read_text()
    anchor='            geo,gstats=static_geometry_loss'
    assert original.count(anchor)==1 and original.count('import train_pair as native')==1
    modified=original.replace('import train_pair as native','import train_pair as native\nfrom road_masks import add_road_gradient').replace(
        anchor,'            if not historical_front(cam):routed=add_road_gradient(p,cam,routed,stats)\n'+anchor)
    prior=W/'s1_road_fov_20261225/road/runtime/code/train.py'
    assert modified==prior.read_text()
    modified=modified.replace('from road_masks import add_road_gradient','from road_masks import add_road_gradient\nfrom median_depth import add_median_depth')
    modified=modified.replace(anchor,'            routed=add_median_depth(p,cam,routed,stats,b)\n'+anchor)
    assert modified==(Path(overlay['folder'])/'train.py').read_text()
    modified=modified.replace('class NativeStatic(', 'import compact_io\ncompact_io.install()\nclass NativeStatic(')
    path.write_text(modified)
    changed={k:[v,args[k]] for k,v in src.items() if k not in ('source_path','editable_root','editable_contract') and args[k]!=v}
    assert changed=={'neg_fov':[True,False]}
    save(r/'config_C.json',args)
    files={str(p.relative_to(r)):sha(p) for k in ('code','base_code','engine') for p in (r/k).rglob('*.py')}
    changes=sorted(f for f,h in files.items() if not (B/f).is_file() or sha(B/f)!=h)
    assert changes==['code/compact_io.py','code/median_depth.py','code/road_masks.py','code/road_rgb.py','code/train.py']
    for f in ['config_C.json','protocol.json','evidence/shadow_evidence.json','evidence/actor_roster.json','inputs/transform_matrix.txt']:
        files[f]=sha(r/f)
    srcfiles=[A/'isolate.py',A/'worker.py',A/'render.py',U/'launch065.py',U/'assemble.py',B/'ops/run_front3.py',B/'config_C.json',B/'checks/front3_contract.json']
    srcfiles.extend([A/'stage_space.py',A/'source_transform.py',A/'road_masks.py',A.parent/'s1_side_audit_20261225/records/road.json'])
    srcfiles.extend([K/'records/targets.json',K/'median_depth.py',A/'compact_io.py',A/'export_extra.py',A.parent/'s1_a3_visibility_20261225/probe.py'])
    pin=dict(name=name,files=files,changed_config=changed,changed_source=changes,launcher={str(s):sha(s) for s in srcfiles},
        parent='S1_front3_vehicle_box_only_20261210',old5k_sha=read(O/'gpu/paired/proof.json')['old_weights'])
    save(root/'build.json',pin)
    print(name,changed,changes,len(files),sha(root/'build.json'))
def verify(name):
    root,r=setup(name)
    check=read(root/'build.json')
    assert check['name']==name and __debug__
    for k,h in [*check['files'].items(),*check['launcher'].items()]:
        assert sha(r/k)==h,k
    return sha(root/'build.json')
if __name__=='__main__':
    assert __debug__ and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    create(sys.argv[1]);verify(sys.argv[1])
