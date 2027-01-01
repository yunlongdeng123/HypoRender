"""Portable report for the last diagnostics and nominal scaling run. No large assets."""
import sys,json,shutil,hashlib
from pathlib import Path
H=Path(__file__).resolve().parent
B=H.parent/'s1_surface_20261231'
if not B.exists():B=H.parent/'surface'

def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,b):
    if p.is_file() and '--verify' in sys.argv:assert p.read_bytes()==b,p
    elif '--verify' in sys.argv:raise FileNotFoundError(p)
    else:p.write_bytes(b)
def generate():
    target=Path(sys.argv[1]).resolve()
    target.mkdir(exist_ok=True,parents=True)
    assert target not in (H,B)
    z=read(B/'results.json');detail=read(B/'detail.json')
    assert z['detail']==sha(B/'detail.json')
    decision=read(H/'decision.json')
    assert decision['evidence_sha256']==sha(B/'results.json') and decision['checkpoint']==z['checkpoint']
    assert decision['decision']=='scale_to_25000'
    data=dict(diag=z,texture=detail['summary'])
    raw=[]
    for file in sorted(B.glob('z_left_*.json')):
        v=read(B/('score_'+file.name));assert v['source']==sha(file)
        for x,r in zip(read(file)['rows'],v['rows']):
            assert x['raw']==r['raw'] and x['actor']==r['actor'] and x['group']==r['group']
            keys=['neff','major_px','short_cm','depth_cm']
            row=dict(actor=x['actor'],raw=x['raw'],group=x['group'])
            for k in ['G10','Omni40']:row[k]=[x[k][m] for m in keys]+[r['scores'][k]['lp']]
            raw.append(row)
    assert len(raw)==150
    data['rows']=raw
    rec=read(H/'done.json');score=read(H/'summary.json');coh=read(H/'cohorts.json');more=read(H/'details20.json')
    assert coh['summary_sha256']==sha(H/'summary.json') and coh['keys']==z['keys']
    assert rec['hardware']['decision']==sha(H/'decision.json') and rec['hardware']['parent']==z['checkpoint']
    assert rec['formal']['updates']==rec['step']==20000 and rec['formal']['views']==597
    assert rec['pilot']['status']=='PASS' and rec['pilot']['cuda_seconds']>=600
    assert rec['checkpoint']==score['provenance']['contract']['checkpoint'] and more['manifest']==rec['manifest']
    contract=score['provenance']['contract']
    assert contract['receipts']['done']==sha(H/'done.json') and contract['receipts']['manifest']==rec['manifest']
    assert contract['adapter']==sha(H/'accept.py') and contract['receipts']['proof']==rec['proof']
    assert more['prior']==z['detail'] and more['code']==sha(H/'details20.py')
    models=['G10','F20','Omni40']
    data['scaled']={}
    for name in models:
        model=score['models'][name];common=model['common14']
        assert common['actors_equal']['n']==14 and sum(r['n'] for r in common['by_actor'].values())==2079
        assert model['whole']['n']==597
        data['scaled'][name]=dict(body=common['actors_equal'],vehicles=common['by_actor'],scene=model['whole'],
            outside=model['background']['outside'],near=model['background']['near'],
            matched=score['registration']['legacy_832']['vehicles']['all']['models'][name]['le2'],
            hard=coh['left_only']['models'][name]['target_lpips'],
            paired=coh['left_paired']['models'][name]['target_lpips'],fast=coh['fast']['models'][name]['target_lpips'])
    assert abs(data['scaled']['G10']['body']['target_lpips']-data['scaled']['Omni40']['body']['target_lpips']-z['common14'])<1.e-12
    data['pairs']={}
    for key in ['F20_minus_G10','F20_minus_Omni40']:
        pair=score['pairs'][key]['common14']['target_lpips']
        assert pair['pairs']==2079 and pair['matched_raws']==199
        data['pairs'][key]=dict(delta=pair['delta'],interval=pair['blocks']['10']['p95'],wins=pair['actor_count']['wins'])
    cmp=score['pairs']['F20_minus_Omni40']
    data['ci']={k:v['p95'] for k,v in cmp['common14']['target_lpips']['by_actor_intervals'].items()}
    data['whole_ci']=cmp['whole']['lpips']['blocks']['10']['p95']
    data['ctx_ci']=cmp['common14']['context_lpips']['blocks']['10']['p95']
    data['anchors']={r['actor']:r['models'] for r in score['fixed_observations'] if r['camera']=='CAM_FRONT'
                     and (r['actor'],r['raw']) in [('a3',79),('a7',154)]}
    assert len(data['anchors'])==2 and len(data['ci'])==14
    assert [cmp['common14'][metric]['actor_count']['wins'] for metric in
            ['target_lpips','target_ssim_y','target_psnr','context_lpips']]==[14,14,14,4]
    data['ledger']=dict(hours=rec['extension_cuda_seconds']/3600,pilot=rec['pilot']['cuda_seconds'],
        replay=rec['pilot']['replay_cuda_seconds'],error=rec['pilot']['replay']['max_abs_loss_error'],
        peak=max(x['peak_mib'] for x in rec['formal']['stages'].values()))
    assert rec['pause']['used_for_scoring']==20000 and rec['extension_steps']==10000
    data['pause']=rec['pause']
    own=read(H/'ownership.json')
    assert own['source']==sha(H/'ownership.py') and own['keys']==z['keys']
    assert own['F20']['sha']==contract['receipts']['dense']
    assert own['F20']['valid']==own['G10']['valid']==2019
    data['own']=own
    data['gap']=coh['lpips']
    data['hard_by_car']=coh['left_only']['by_actor']
    assert sum(row['n'] for row in data['hard_by_car'].values())==75
    for tag in ('G10','F20'):
        gap=data['gap'][tag]
        assert abs(gap['actor_equal_gap']-gap['hard_contribution']-gap['remainder'])<1e-10
        share=sum(row['n']*(row['models'][tag]['target_lpips']-row['models']['Omni40']['target_lpips'])
                  /data['scaled'][tag]['vehicles'][actor]['n']/14 for actor,row in data['hard_by_car'].items())
        assert abs(share-gap['hard_contribution'])<1e-10
    optical=read(H/'geometry20.json')
    assert optical['views']==75 and optical['source']==sha(H/'geometry20.py')
    assert optical['checkpoint']==rec['checkpoint'] and optical['project']==sha(B/'project.py')
    assert optical['optics']==sha(B/'optics.py')
    data['optical']=dict(avg=optical['avg'],pixels=optical['pixels'],mae=optical['mae'])
    data['more']=more['avg']
    data['samples']=more['samples']
    files=[H/(f+'.json') for f in ['decision','summary','cohorts','details20','geometry20','ownership','done']]+[B/'results.json',B/'detail.json']
    for f in files:write(target/f.name,f.read_bytes())
    for row in more['samples']:
        assert row['file']==row['actor']+'.webp'
        f=target/row['file']
        if not f.exists():f=Path('/root/autodl-tmp/_wsjob/s1_geometry_20261231/review20/figures')/row['file']
        assert sha(f)==row['sha'];write(target/f.name,f.read_bytes())
    text=(H/'view.html').read_text('utf8')
    assert text.count('__DATA__')==1
    page=text.replace('__DATA__',json.dumps(data,sort_keys=True,allow_nan=False,separators=(',',':')))
    write(target/'index.html',page.encode('utf8'))
    proof={f.name:sha(f) for f in sorted([target/x.name for x in files]+[target/'index.html']+[target/r['file'] for r in more['samples']])}
    write(target/'proof.json',(json.dumps(proof,sort_keys=True,indent=2)+'\n').encode())
    print(proof['index.html'])
if __name__=='__main__':generate()
