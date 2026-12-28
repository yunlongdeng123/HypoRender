"""Produce a small accounting record from the closed receipts only. Never copy arrays."""
from archive import *
def pick(v,keys):return {k:v[k] for k in keys.split()}
def main(goal):
    assert goal in (0,5000,10000,15000,20000,25000,30000,35000)
    s=J/'scale'
    stages={};gates={};manifest={}
    def engineering(tag,folder,mode=None):
        if mode=='H':
            p=folder/'smoke_passed.json'
            gate=read(p)
            wall=gate['smoke_seconds'];drift=gate['max_loss_abs']
            sub=[folder/k for k in ('smoke','replay')]
        elif mode:
            p=folder/(mode+'_passed.json')
            gate=read(p);wall=gate['cuda_s'];drift=gate['max_loss_abs']
            sub=[folder/(mode+'_'+k) for k in ('smoke','replay')]
        else:
            p=folder/'job/passed.json'
            gate=read(p);wall=gate['cuda_s'];drift=gate['loss_max_abs']
            assert gate['full_restore']['exact'] and gate['transition_step']==2001
            info=read(folder/'job/timing.json')['totals']
            sub=[]
        if sub:
            a,b=[read(q/'receipt.json') for q in sub]
            assert [sha(q/'receipt.json') for q in sub]==[gate[k] for k in ('smoke','replay')]
            ns,nr=a['updates'],b['updates'];rt=b['cuda_s']
        else:
            ns,nr=info['smoke']['updates'],info['replay']['updates'];rt=info['replay']['training_cuda_s']
        assert wall>=600 and nr==11 and drift<=.002
        gates[tag]=dict(smoke=ns,cuda_s=wall,replay=nr,replay_s=rt,max_loss_abs=drift,sha=sha(p))
    def add(tag,folder,ck,ev,num,elapsed,peak,**aux):
        record=read(folder/'archive.json')
        k=str(ck.relative_to(J));item=record['files'][k]
        d=item['data']
        h=read(ck.with_suffix('.pt.json'))['sha256']
        assert d['sha256']==h and d['bytes']==ck.stat().st_size and not ck.is_symlink()
        view=read(ev/'manifest.json')
        assert view['checkpoint']==h and len(view['files'])==117
        stages[tag]=dict(updates=num,cuda_s=elapsed,peak_mib=peak,checkpoint=k,archive=d,receipt=sha(folder/'archive.json'),
                           manifest=sha(ev/'manifest.json'),n=117,**aux)
    engineering('H15_H20',s,'H')
    q=s/'20000';h=read(q/'receipt.json')
    add('H20',q,q/'run/complete_020000.pt',J/'eval/20000',h['updates'],h['cuda_s'],h['peak_mib'],parent=h['parent'])
    for name,folder,ev in [('I05',J/'init/r1',J/'init_eval/I05'),('Z05',J/'coord/trials/z1',J/'coord/eval/Z05')]:
        if name=='Z05' and goal==0:continue
        engineering(name,folder)
        q=folder/'job'
        t=read(q/'complete.json')
        assert t['training_updates']==5000 and t['gate']==sha(q/'passed.json')
        assert t['sha256']==t['evaluation']['checkpoint'] and t['evaluation']['views']==117
        add(name,folder,Path(t['checkpoint']),ev,5000,t['formal_cuda'],max(t[u]['peak_mib'] for u in ('first','second')),
            draws=[t[u]['draws'] for u in ('first','second')],receipt_480=sha(q/'complete.json'),timing=read(q/'timing.json')['totals'])
    r=J/'scale_z'
    for step in range(10000,goal+1,5000):
        tag='Z'+str(step//1000);folder=r/str(step);m=read(folder/'receipt.json')
        if step in (10000,15000):engineering('Z05_Z10' if step==10000 else 'Z10_Z15',r,m['mode'])
        assert m['parent']==stages['Z%02d'%(step//1000-5)]['archive']['sha256'] and m['updates']==5000
        assert sha(folder/'eval/manifest.json')==m['evaluation']
        assert read(folder/'post.json')['evaluation']==sha(folder/'evaluated.json')
        add(tag,folder,Path(m['checkpoint']),folder/'eval',m['updates'],m['cuda_s'],m['peak'],
            parent=m['parent'],topology=m['topology_after_15k'],draws=m['draws'],mode=m['mode'],
            restore=read(folder/'run/roundtrip.json')['equal'],metrics=read(folder/'evaluated.json')['metric_files'])
    for p in ['D02','z1_smoke','z1']:
        f=J/'coord/guard'/p/'manifest.json'
        manifest[p]=dict(**pick(read(f),'prefix_sha count counts mask_sha'),sha=sha(f))
    failed=J/'coord/replay0/z1/job/timing.json'
    abort=dict(cause='initialization count guard before iteration 1',totals=read(failed)['totals'],sha=sha(failed))
    summary=dict(formal=sum(x['updates'] for x in stages.values()),engineering=sum(x['smoke']+x['replay'] for x in gates.values()),
        training_cuda_s=sum(x['cuda_s'] for x in stages.values()),engineering_cuda_s=sum(x['cuda_s']+x['replay_s'] for x in gates.values()))
    save(A/'observed.json',dict(gpu=read(s/'smoke_passed.json')['identity'],goal=goal,stages=stages,gates=gates,selection=manifest,
         summary=summary,first_abort=abort,source=sha(__file__)))
    print(goal,summary)
if __name__=='__main__':main(int(sys.argv[1]))

