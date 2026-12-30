"""Direct U/V comparison. Reuse the frozen P/U metric implementation verbatim."""
import json, hashlib, os, sys, argparse
from pathlib import Path

HERE=Path(__file__).resolve().parent
SRC=HERE.parent/'s1_vehicle_timing_20261229/early/b6_compare.py'
PIN='99b834703523d03920efe61533559270c97a5e90b85d76986651934464860a6d'
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def compare(k):
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and k in (5,10)
    assert digest(SRC)==PIN
    code=SRC.read_text()
    prior="[('B2', f.P, 'P'), ('B6', U, 'U')]"
    trial="[('B6', U, 'U'), ('B6-guarded', V, 'V')]"
    assert code.count(prior)==1
    V=HERE.parent/'s1_vehicle_guarded_20261230'
    ctx=dict(__file__=str(SRC),__name__='frozen_compare',V=V)
    exec(compile(code.replace(prior,trial),str(SRC),'exec'),ctx)
    r=ctx['compare'](k)
    assert r['status']=='PASS' and r['tags']==[f'U{k:02}',f'V{k:02}']
    r['code'][Path(__file__).name]=digest(Path(__file__))
    for i,(base,tag) in enumerate(zip([ctx['U'],V],r['tags'])):
        p=base/'records'/(tag+'.json')
        receipt=json.loads(p.read_bytes())
        assert receipt['arm']==r['arms'][i]
        got=receipt['weights'] if k==5 else receipt['checkpoints'][tag]['sha']
        assert r['checkpoints'][i]==got
        r['sources'][str(p.relative_to(HERE.parents[1]))]=digest(p)
        if k==10:
            b=json.loads((HERE/'benchmark'/(tag+'.json')).read_bytes())
            assert b['evidence']['checkpoint']==got
            assert b['geometry']['all']['good'][0]==r['metrics']['good'][i]
            assert abs(b['native']['actor_equal_lpips'][0]-r['metrics']['lpips_actor'][i])<2e-6
    return r
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('k',type=int,choices=(5,10))
    p.add_argument('--write',action='store_true')
    a=p.parse_args()
    r=compare(a.k)
    if a.write:
        f=HERE/f'guarded_{a.k}.json'
        data=json.dumps(r,allow_nan=False,separators=(',',':'))+'\n'
        if f.exists():
            assert f.read_text()==data
        else:
            with f.open('x') as h:h.write(data)
    print(r['status'],r['tags'],r['intervals']['lpips_actor']['ci95'])
    print({k:[round(x,6) for x in v] for k,v in r['metrics'].items() if k in
             ('psnr','lpips','lpips_actor','a3_079','excluding_079','road','deleted_good','good','solo_good','success','le2')})
