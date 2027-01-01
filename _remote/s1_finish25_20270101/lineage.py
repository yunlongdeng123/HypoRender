"""Trace the actual initialization receipts and parent chain. No checkpoint deserialization."""
from pathlib import Path
import hashlib,json,sys,os,math
H=Path(__file__).resolve().parent
N=Path('/root/autodl-tmp/_wsjob/s1_geometry_20261231')
D=N/'finish25'
INIT='ed01bd5efa197e1760270403286b85371324968f83e0a53584b522f042a48997'
ROAD='ba405bff6d9f061297b81716e9697df8dd7ef9ee2445bd7695f5ac8e320ffee6'
BOUND='f442a16876b1c90387340dec48561366e386090babe81ab8df6c3ca9e2a82fa8'
def sha(p):
    d=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(4<<20),b''):d.update(block)
    return d.hexdigest()
def read(p):return json.loads(p.read_bytes())
def check_initialization(receipt,expected):
    if receipt!=expected:
        raise ValueError('Initialization lineage mismatch: start a new run at step zero')
def capture(p):
    init=p/'capture_box_initialization.json'
    check_initialization(sha(init),INIT)
    assert read(p/'bound.json')['first']==0 and sha(p/'road_initialization_latest.json')==ROAD
    assert read(p/'effective_protocol.json')['origin']['mode']=='from_original_initialization'
    x=read(init);assert x['optimizer_updates']==0
    assert x['static_support']['reassigned']==120441 and x['static_support']['max_error']==0
    return x
def main(dry,verify):
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
    check_initialization(sha(N/'bound.json'),BOUND)
    init=capture(N/'fit1/R')
    assert init['static_support']['overlay']==sha(N/'cover/overlay.npz')
    assert read(N/'cover/manifest.json')['initial']['reassigned']==120441
    pins=read(N/'bound.json')
    assert pins['training_views']==597 and pins['seed']==0 and pins['ablation']=='joint_support_column_readout'
    chain=[];prior=None;i=0
    for name,step in [('fit1/R',2000),('fit1/5000',5000),('fit1/10000',10000),('fit1/15000',15000),
                      ('fit1/20000',20000),('fit1/25000',21000),('finish25/formal',25000)]:
        p=N/name
        b=read(p/'bound.json');assert b['pins']==BOUND and b['first']==i and b['stop']==(25000 if step==21000 else step)
        if i:
            restore=read(p/'restore.json')
            assert restore['parent']==prior and not (p/'capture_box_initialization.json').exists()
            assert restore['exact']==(i!=2000)
            if i==2000:assert set(restore['exclusions'])=={'method','origin','shadow_contract'}
        if dry and step==25000:break
        ck=p/('rolling/step_021000.pt' if step==21000 else f'complete_{step:06d}.pt')
        meta=read(ck.with_suffix('.pt.json'))
        assert meta['step']==step and meta['status']=='COMPLETE_STATE_SAVED'
        n=0
        for line in (p/'steps.jsonl').open('rb'):
            if i+n>=step:break
            r=json.loads(line)
            assert r['step']==i+n+1 and math.isfinite(r['loss'])
            st=r['stats']
            assert 'covered_term' in st and not any(k.startswith(('visibility_','center_injected')) for k in st)
            n+=1
        assert n==step-i
        chain.append(dict(run=name,first=i,stop=step,parent=prior,checkpoint=meta['sha256'],
             restore=('fresh' if not i else ('shared_R_to_SH' if i==2000 else 'exact')),
             initialization=INIT,coverage_loss_steps=n,visibility_adapter_steps=0))
        i,prior=step,meta['sha256']
    probes={}
    for arm in ('shape','center'):
        p=N/f'joint01/{arm}/smoke'
        assert capture(p)==init and read(p/'bound.json')['pins']==BOUND
        lines=[json.loads(t) for t in (p/'steps.jsonl').read_bytes().splitlines()]
        assert len(lines)==611 and all(t['step']==j and 'visibility_step' in t['stats'] for j,t in enumerate(lines,1))
        count=sum(t['stats']['center_injected']>0 for t in lines)
        assert (count>0)==(arm=='center')
        probes[arm]=dict(initialization=INIT,road=ROAD,visibility_steps=611,position_injected_steps=count,
            checkpoint=read(p/'complete_000611.pt.json')['sha256'],promoted=False)
    print('INIT_PASS',i,INIT,probes)
    if dry:return
    assert chain[-3]['checkpoint']==read(N/'review20/done.json')['checkpoint']
    assert i==25000 and prior==read(D/'done.json')['checkpoint']
    rec=dict(initialization=INIT,road=ROAD,input_binding=BOUND,seed=pins['seed'],static=init['static_support'],
          policy=pins['ablation'],stages=chain,probes=probes,script=sha(Path(__file__)))
    path=H/'lineage.json'
    payload=(json.dumps(rec,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode()
    if verify or path.exists():assert path.read_bytes()==payload
    else:
        with path.open('xb') as f:f.write(payload)
if __name__=='__main__':
    assert sys.argv[1:] in ([],['--verify'],['--prefix'])
    main(sys.argv[1:]==['--prefix'],sys.argv[1:]==['--verify'])
