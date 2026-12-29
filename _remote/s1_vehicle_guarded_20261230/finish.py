"""Cross-validate stage identity, charged work, all-apparatus support, and paired denominators."""
import json,hashlib
from pathlib import Path
import numpy as np
B=Path(__file__).resolve().parent
J=Path('/root/autodl-tmp/_wsjob')/B.name
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for buf in iter(lambda:f.read(4<<20),b''):h.update(buf)
    return h.hexdigest()
def read(p):return json.loads(p.read_bytes())
def load(p):return read(B/(p+'.json'))
def final():
    a=load('records/V05')
    b=load('records/test')
    root=J/'scale_z/10000'
    f=read(root/'receipt.json')
    gate=Path(f['gate_path'])
    g=read(gate)
    assert g['cuda_s']>=600 and g['max_loss_abs']<=.002 and g['replayed']==11
    assert f['gate']==sha(gate)
    assert f['last']==10000 and f['first']==5001 and f['updates']==5000 and f['parent']==a['weights']
    assert f['pins']['seed']==a['weights'] and g['pins']==f['pins'] and g['hardware']==f['hardware']
    verified={}
    billing=[]
    for kind in ['smoke','replay','formal']:
        folder=root if kind=='formal' else gate.parent/('low_'+kind)
        rec=read(folder/'receipt.json')
        assert rec['hardware']==f['hardware'] and rec['pins']==f['pins']
        if kind!='formal':assert sha(folder/'receipt.json')==g[kind]
        arch=read(folder/'archive.json')
        assert rec['sha256']==arch['sha']
        restore=read(folder/'run/roundtrip.json')
        assert restore['equal']['exact'] and not restore['equal']['exclusions']
        states={}
        for k,v in arch['files'].items():
            if 'data' not in v:continue
            p=J/k
            t=v['data']
            assert p.is_symlink()==v['link'] and read(p.with_suffix('.pt.json'))['sha256']==t['sha256']
            assert Path(t['path']).stat().st_size==t['bytes']==p.stat().st_size
            if p.is_symlink():assert p.resolve()==Path(t['path']).resolve()
            states[k]=t
        assert str(Path(rec['checkpoint']).relative_to(J)) in states
        if kind=='formal':assert not Path(rec['checkpoint']).is_symlink() and sha(Path(rec['checkpoint']))==rec['sha256']
        verified[kind]=dict(states=states,archive=sha(folder/'archive.json'),receipt=sha(folder/'receipt.json'),
            restore=restore['equal'],lr=rec['lr'],first=rec['first'],last=rec['last'],evaluation=rec.get('evaluation'),
            total_wall_s=rec['total_wall_s'],peak_mib=rec['peak'])
        billing.append(dict(stage=10,kind=kind,updates=rec['updates'],training_cuda_s=rec['cuda_s']))
    for name in [a,b]:
        for k,v in name['timing']['totals'].items():
            if v['updates']:billing.append(dict(stage=5,kind=k,updates=v['updates'],training_cuda_s=v['training_cuda_s']))
    assert sum(x['updates'] for x in billing if x['kind']=='formal')==10000
    logs=['formal_R/steps.jsonl','formal_SH/steps.jsonl']
    def samples(path):
        for l in path.read_text().splitlines():
            v=json.loads(l)
            yield [v[k] for k in ('step','camera_name','raw','observation_id','pose_timestamp','time_shift')]
    def history(j,t):
        a=[i for p in logs for i in samples(j/t/'job'/p)]
        return a+list(samples(j/'scale_z/10000/run/steps.jsonl'))
    ours=history(J,'V05')
    assert len(ours)==10000 and ours==history(J.parent/'s1_vehicle_lr_20261228','L05')
    assert [row[0] for row in ours]==list(range(1,10001))
    assert ours==history(J.parent/'s1_vehicle_staged_20261229','P05')
    runs={}
    for tag,lab in [('V05','quality_lr'),('V10','quality_lr_V10')]:
        geo=load('stage_geometry_'+tag)
        qual=load(lab)
        m=load('overlap_'+tag)
        manifest=J/'score'/tag/'manifest.json'
        cap=read(manifest)
        assert cap['views']==117 and cap['optimizer_updates']==0
        assert sha(manifest)==geo['inputs'][1]==qual['inputs'][tag]
        assert cap['checkpoint']==geo['checkpoints'][1]==qual['checkpoints'][tag]==(a['weights'] if tag=='V05' else f['sha256'])
        assert m['order']==qual['order'][:2] and len(m['rows'])==26
        assert qual['summary']['actor_mean']['n']==15 and len(qual['rows'])==377
        assert geo['groups']['all']['eligible']==48 and geo['groups']['all']['rays']==6359
        assert len(geo['rows'])==54
        for e in m['examples']+qual['examples']:
            p=J/'figures'/e['file']
            assert p.stat().st_size==e['bytes'] and sha(p)==e['sha']
        full=load('whole_'+tag)
        assert full['views']==117 and full['checkpoints']==geo['checkpoints']
        assert load('rescue_road_'+tag)['checkpoints']==geo['checkpoints']
        tail=load('tail_actor_'+tag)
        assert tail['status']=='PASS' and tail['checkpoint']==cap['checkpoint'] and len(tail['rows'])==6
        runs[tag]=dict(views=cap['views'],sha=cap['checkpoint'],manifest=sha(manifest),physical=full['summary']['all']['psnr']['mean'][1],
            subjects={r['name']:r for r in geo['rows'] if r.get('px') is not None},quality=qual['rows'])
    z,l=runs['V05'],runs['V10']
    assert z['subjects'].keys()==l['subjects'].keys()
    assert [q['key'] for q in z['quality']]==[q['key'] for q in l['quality']]
    reg={k:z['subjects'][k]['px']+l['subjects'][k]['px'] for k in z['subjects']}
    common={k:v for k,v in reg.items() if None not in v}
    def dist(v):
        return dict(n=len(v),mean=np.mean(v,0).tolist() if v else None,p95=np.percentile(v,95,axis=0).tolist() if v else None)
    all4=dist(list(common.values()))
    moves={}
    for i in (0,1):
        x=[k for k,v in reg.items() if v[i] is not None and v[i+2] is not None]
        moves[['original','trial'][i]]=dict(same=dist([[reg[k][i],reg[k][i+2]] for k in x]),
          gained=[k for k,v in reg.items() if v[i] is None and v[i+2] is not None],
          lost=[k for k,v in reg.items() if v[i] is not None and v[i+2] is None])
    for t in runs.values():
        del t['subjects'],t['quality']
    actors={}
    for key in ('a17','a3','a7','a9','all'):
        g5=load('stage_geometry_V05')['groups'].get(key,{})
        g10=load('stage_geometry_V10')['groups'].get(key,{})
        if g5.get('rays'):
            assert g5['rays']==g10['rays']
            actors[key]=dict(rays=g5['rays'],good=g5['good']+g10['good'],solo=g5['solo_good']+g10['solo_good'])
    screens={k:load('screen_'+k)['elapsed'] for k in ('V05','V10')}
    result=dict(arm='B6-guarded',rgb=[960,640],first_960=500,geometry=[480,320],B2_matched_draws=len(ours),source=sha(Path(__file__)),matched_draws=len(ours),hardware=f['hardware'],archive_verified=verified,extensions=dict(
        gate=sha(gate),max_loss_abs=g['max_loss_abs'],replayed=g['replayed'],cuda_s=g['cuda_s'],end=g['end']),
        billing=billing,probe_wall_s=screens,checkpoints=runs,order=['L05','V05','L10','V10'],fourway=all4,
        fourway_keys=sorted(common),transition=moves,actors=actors)
    p=B/'records/V10.json'
    text=json.dumps(result,ensure_ascii=False,allow_nan=False,indent=1)+'\n'
    if p.exists():assert p.read_text()==text
    else:p.write_text(text)
    print('EVALUATION PASS',sha(p),all4,billing)
if __name__=='__main__':final()
