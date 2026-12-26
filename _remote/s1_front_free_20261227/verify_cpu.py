"""Read back the paired decision and indexed outputs without accessing large source data outside the instance."""
from fixed import *
def run():
    assert not Path('/dev/nvidia0').exists() and int((G/'recovery.exit').read_text())==0
    assert int((G/'controller.initial.exit').read_text())==1
    data=A/'records/F10'
    load=lambda x:read(data/(x+'.json'))
    s=read(A/'records/ssd.json')
    assert s['status']=='SSD_VERIFIED_CLOUD_PENDING' and s['boot']==boot()
    assert s['proof']['recovery']['original_log']==sha(G/'controller.log')
    assert s['proof']['recovery']['optimizer_updates']==0 and s['proof']['updates']==5000
    x=load('geometry')
    assert x['status']=='PASS' and x['mode']=='F10' and not x['self_test_only']
    for k,v in x['source_files'].items():assert sha(A/'metrics'/k)==v
    for k,v in x['records'].items():assert sha(data/(k+'.json'))==v
    for k in ['scope','spill']:assert sha(A/(k+'.py'))==load(k)['code']
    assert sha(A/'repeat.py')==load('repeat')['source']
    assert load('visual')==read(A/'photometry/visual_F10.json')
    assert len(load('figures'))==12
    for y in load('figures'):assert sha(G/'figures/F10'/y['file'])==y['sha256']
    q=load('training')
    assert q['new']['sha256']==x['inputs']['F10']['checkpoint']==s['archives']['F10']['checkpoint']['sha256']
    assert q['gate']['updates']==812 and q['first_audit']['step']==5002 and q['trace_matches']==5000
    assert q['new']['draws']==q['original']['draws']
    assert q['new']['parent_sha256']==q['original']['parent_sha256']==PIN
    front=load('scope')['groups']['all']
    assert front['accurate']==[3718,3847] and front['too_near']==[349,212]
    dual=load('crossroad')['inside_both']
    assert dual['intersection']==837 and dual['pairs']['10kF10']['n']==839 and dual['n']==890
    assert [dual['by_method'][k]['both_ok'] for k in ['10k','F10']]==[719,728]
    right=load('spill')
    assert right['groups']['late']['all']['accurate']==[8412,8142]
    assert right['groups']['right']['all']['accurate']==[3367,3309]
    assert sum(r['weak'][1]-r['weak'][0] for i,r in right['holes'].items() if int(i)>100)==2001
    assert sum(r['supported'][1]-r['supported'][0] for i,r in right['holes'].items() if int(i)>100)==27
    assert all(r['accurate'][0]>r['accurate'][1] for i,r in right['raw'].items() if int(i)>100)
    lost=[r['lost'] for r in right['groups'].values()]
    assert sum(r['n'] for r in lost)==400 and sum(r['n']-r['visible'][1] for r in lost)==312
    assert sum(r['within2px'] for r in lost)==0
    assert read(A/'decision.json')['promote']==False
    browser=read(A/'browser.json')
    assert len(browser)==4 and all(not r['overflow'] and not r['errors'] and r['plates']==12 for r in browser)
    assert browser[-1]['pixel_checks']==24
    receipt=dict(status='CPU_COMPLETE_SSD_VERIFIED_CLOUD_PENDING',utc_epoch=time.time(),boot=boot(),free=mem(),
        checks={k:sha(A/k) for k in ['records/ssd.json','index.html','decision.json','README.md','browser.json','verify_cpu.py','records/F10/geometry.json','records/F10/visual.json','records/F10/training.json','records/F10/spill.json','records/F10/repeat.json']})
    save(G/'cpu_receipt.json',receipt)
    save(A/'records/cpu_receipt.json',receipt)
    print(receipt['status'],receipt['free'])
if __name__=='__main__':run()
