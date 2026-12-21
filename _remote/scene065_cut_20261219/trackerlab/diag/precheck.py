"""CPU contract tests with recorded metadata. Synthetic routing calls are never model results."""
import os, sys, subprocess, ast, json, hashlib
import numpy as np
from sweep import read, write, sha, D,T,J, TIMES, INDEX, PHASES, NAMES, cut, logged, agree, real
from pixels import make

class Dry:
    def __init__(self,name):
        self.name=name
        self.pre=None
        self.calls=0
        self.reset()
    def reset(self):self.history=[]
    def snapshot(self):return tuple(self.history)
    def restore(self,s):self.history=list(s)
    def run(self,frame,variant,first,skip=False):
        assert set(frame)=={'rig','raw','timestamp_us','speed','yaw_rate','T_map_ego','variants'} or set(frame)=={'rig','raw','timestamp_us','speed','yaw_rate','T_map_ego','variants','sensor_sha256'}
        assert set(variant)=={'views','bgr'} and set(variant['views'])=={'front','front_right','front_left'}
        if skip:assert self.history and self.name!='sd'
        if self.history:assert self.history[-1][0]+5==frame['raw']
        self.calls+=1
        self.history.append((frame['raw'],variant['bgr']))
        key=int(hashlib.sha256(str(self.history).encode()).hexdigest()[:6],16)
        return dict(raw=frame['raw'],bgr=variant['bgr'],tracks=[],plan=[[0.,key]]*6,
                    prev_bev=len(self.history)>1)

def weights():
    out={}
    for name,file,expected in [
        ('sd','trackerlab/sparsedrive/stage2.pth','a9786bd3398907666ef436b287b465d6de8c424467413648e4614e0b884db7ad'),
        ('vad','trackerlab/vad/VAD/ckpts/VAD_base.pth','4086547b921fee23139b09f0b79fd53a8b66dd02dd791ea80454d8237cefe4c4'),
        ('uniad','uniad/u101.pth','0ad0c2f5dc9788a41c313305779ea49346aeb742d1f6bb5ad25c46f9beffc990')]:
        p=J/file
        h=hashlib.sha256()
        with p.open('rb') as f:
            for b in iter(lambda:f.read(2**20),b''):h.update(b)
        assert h.hexdigest()==expected
        out[name]=dict(file=file,bytes=p.stat().st_size,sha256=expected)
    return out

def checks():
    assert __debug__ and sha(T/'inputs.json')==INDEX
    assert read(D/'pixels.json')==make()
    assert read(D/'range_probe.json')['archive_checked'] and read(D/'range_check.json')['binding']['exposures']==597
    for p in ('encoder','shift'):
        q=read(D/(p+'.json'))
        assert q['source']==sha(D/(p+'.py')) and q['inputs']==INDEX
    pars=read(D/'real_parser.json')
    assert pars['index']==sha(real.INDEX) and pars['matches_geometry'] and pars['code']==sha(D/'real_parser.py')
    for k,s in pars['pins'].items():assert sha(J/k)==s
    for q in D.glob('*.py'):ast.parse(q.read_text())
    subprocess.run(['bash','-n',str(D/'run.sh')],check=True)
    counts={}
    for model in NAMES:
        counts[model]={}
        for phase in PHASES:
            policy=Dry(model)
            x=logged(policy,None) if phase=='log' else cut(policy,phase,None,stub=True)
            counts[model][phase]=policy.calls
            assert policy.calls==x['forwards']
            if phase=='range':
                assert len(x['observations'])==68
                for i in TIMES:
                    r=[v for v in x['observations'] if v['raw']==i]
                    assert len(r)==17 and len({v['plan'][0][1] for v in r})==2
            elif phase=='image':
                assert len(x['controls'])==12
                for r in x['observations']:
                    assert r['prefix_steps']==(0 if r['mode']=='cold' else r['raw']//5)
            elif phase=='log':
                for a in x['observations']:
                    if a['raw']==75:assert not a['a17']['visible']
    import prefix
    for model in NAMES:
        p=Dry(model)
        test=prefix.run(p,stub=True)
        assert test['forwards']==p.calls and len(test['history'])==3
        counts[model]['prefix']=p.calls
    n=0
    a=dict(bgr='x',raw=75,plan=[[0,1]]*6,a17=dict(hit=False,within=False,local=0.,id=None))
    for b in [dict(a,bgr='y'),dict(a,plan=[[1,1]]*6),dict(a,a17=dict(a['a17'],local=.1)),dict(a,a17=dict(a['a17'],id=7))]:
        try:agree(a,b)
        except AssertionError:n+=1
    assert n==4
    fixtures=read(T/'scores_gpu.json')
    u=fixtures['uniad_archived']['actual']['frames']
    s=fixtures['new']['sparsedrive']['actual']['frames']
    v=fixtures['new']['vad']['actual']['frames']
    for i in (14,15):
        assert s[i]['hit'] and (u[i]['hit']==v[i]['hit']==(i==14))
    assert u[15]['query_error']<2.5 and v[15]['within']
    for k,v in read(D/'range_check.json')['code'].items():assert sha(J/k)==v
    for k,v in read(D/'encoder.json').items():
        if k in ('uniad','vad'):
            for file,key in v['files'].items():assert sha(J/file)==key
    return dict(index=INDEX,weights=weights(),counts=counts,synthetic_routes=sum(sum(d.values()) for d in counts.values()),
                routing_network_calls=0,rejected_controls=n,renderer_verified=False,
                code={p.name:sha(p) for p in sorted(D.glob('*.py'))},launcher=sha(D/'run.sh'),
                receipts={k:sha(D/k) for k in ('encoder.json','shift.json','range_check.json','range_probe.json',
                    'real_parser.json','real.json','pixels.json')},
                assets={k:sha(J/k) for k in ('world.py','uniad/serve.py','uniad/pose101.py','uniad/pose.py','uniad/rear.json',
                    'trackwhy/probe.py','trackerlab/inputs.py','trackerlab/benchmark.py','trackerlab/sparsedrive/adapter.py',
                    'trackerlab/sparsedrive/model.py','trackerlab/vad/bridge.py','trackerlab/vad/views.py','trackerlab/scores_gpu.json')})

if __name__=='__main__':
    info=checks()
    print(info['counts'],info['synthetic_routes'],flush=True)
    if '--seal' in sys.argv:write(D/'precheck.json',info)
