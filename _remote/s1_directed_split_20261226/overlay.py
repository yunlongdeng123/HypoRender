"""Build a two-file training overlay in its own directory. Does not patch existing runs."""
from pathlib import Path
import hashlib,json,shutil,argparse
K=Path(__file__).resolve().parent
W=Path('/root/autodl-tmp/_wsjob')
F=W/K.name
base=W/'s1_road_fov_20261225/road/runtime/code'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def build(enable):
    src=base/'train.py'
    record=json.loads((K/'records/adapter.json').read_bytes())
    assert sha(src)==record['base'] and sha(K/'median_depth.py')==record['adapter']
    assert sha(K/'records/targets.json')==record['targets']
    dst=F/'overlay'/('median' if enable else 'control')
    dst.mkdir(exist_ok=True,parents=True)
    assert dst.resolve()==dst and not any(x.is_symlink() or x.stat().st_nlink!=1 for x in dst.iterdir())
    s=src.read_text()
    ix='            if not historical_front(cam):routed=add_road_gradient(p,cam,routed,stats)'
    imp='from road_masks import add_road_gradient'
    assert s.count(ix)==s.count(imp)==1 and 'median_depth' not in s
    if enable:
        out=s.replace(imp,imp+'\nfrom median_depth import add_median_depth')
        out=out.replace(ix,ix+'\n            routed=add_median_depth(p,cam,routed,stats,b)')
        shutil.copyfile(K/'median_depth.py',dst/'median_depth.py')
        (dst/'train.py').write_text(out)
        assert ''.join(l for l in out.splitlines(True) if 'median_depth' not in l)==s
    else:
        shutil.copyfile(src,dst/'train.py')
        assert sha(dst/'train.py')==sha(src)
    for p in dst.glob('*.py'):compile(p.read_bytes(),p.name,'exec')
    return dict(folder=str(dst),files={p.name:sha(p) for p in sorted(dst.glob('*.py'))})
if __name__=='__main__':
    res=dict(source=sha(Path(__file__)),control=build(False),candidate=build(True),enabled_in_baseline=False)
    assert res['control']['files']['train.py']!=res['candidate']['files']['train.py']
    (K/'records/overlay.json').write_text(json.dumps(res,indent=1)+'\n')
    print(res)
