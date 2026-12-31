"""Build only in a separate, verified sample directory."""
from pathlib import Path
import hashlib,json,sys
H=Path(__file__).resolve().parent
def read(name):return json.loads((H/name).read_bytes())
def hashfile(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def publish(dest):
    dest=dest.resolve()
    if dest==H or any(dest.glob('*.npy')) or any(dest.glob('*.pt')):raise ValueError('Use a separate report directory')
    assets=read('illustrations.json')
    for r in assets['rows']:
        assert hashfile(dest/r['file'])==r['sha256']
    assert assets['script']==hashfile(H/'illustrate.py')
    src=read('proof.json')
    for k,h in src['files'].items():assert hashfile(H/k)==h,k
    base=H.parent/'s1_mechanism_20261231'
    if not base.exists():base=H.parent/'diag'
    assert src['style']==hashfile(base/'report.html')
    css=(base/'report.html').read_text(encoding='utf8').split('<style>')[1].split('</style>')[0]
    data=read('results.json')
    rows=[]
    for r in assets['rows']:
        tag=r['actor']
        a,b,c=[read('result_'+k+'_left_only_'+tag+'.json')['rows'] for k in ('ramp','refit','angle')]
        for u,v,w in zip(a,b,c):
            assert u['raw']==v['raw']==w['raw']
            rows.append([tag,u['raw'],u['omni'],*[u['lp'][k] for k in ('native','soft_32','p6_cold32','p6_warm')],v['lp']['block_cross'],w['lp']['block_view']])
    assert len(rows)==75
    for k in ('ramp_left_only','refit_left_only','refit_left_paired','angle_left_only'):
        data[k].pop('stats')
    data.update(samples=assets['rows'],rows=rows)
    page=(H/'view.html').read_text(encoding='utf8').replace('%%CSS%%',css).replace('%%DATA%%',json.dumps(data,separators=(',',':')))
    for name in list(src['files'])+['proof.json','illustrations.json']:
        if name.endswith('.json'):(dest/name).write_bytes((H/name).read_bytes())
    (dest/'index.html').write_bytes(page.encode())
    print('report',len(rows),hashfile(dest/'index.html'))
if __name__=='__main__':publish(Path(sys.argv[1]))
