"""Isolate the current RGB choice with an identical, recomputed policy history in both arms."""
from fixed_inputs2 import J, O, serve, world, rows, check_tracks, hits, controls, np
from pathlib import Path
import sys

def main(name):
    assert name.isidentifier()
    experiment=J/'recam'/name
    audit=J/'mvcheck'/('guided_'+name)/'metrics.json'
    report=world.read(audit)
    assert report['recam_experiment']==name
    # Do not replay probes with invalid temporal padding or visible collapse.
    for exp in experiment.glob('end[0-9][0-9][0-9]'):
        for key in ('control','source'):
            rec=world.read(exp/key/'receipt.json')
            assert rec['grid']==121 and rec['outputs'][-1]['correlation']>.70
    src=J/'work'/'diff115'/'L1'
    init=world.read(src/'driver.json')
    seq=world.read(src/'rollout.json')['states']
    sc=world.Scene()
    agent=serve.Agent()
    occ=agent.model.module.occ_head
    old=occ.forward_test
    captures={}
    def record(*a,**kw):
        result=old(*a,**kw)
        captures['mask']=result['seg_out'].detach().cpu().numpy()[0,:,0]
        return result
    occ.forward_test=record
    out=[];calls=0
    for exp in sorted(experiment.glob('end[0-9][0-9][0-9]')):
        t=int(exp.name[-3:])
        assert 10<=t<=95 and t%5==0
        arms={}
        for key in ['control','source']:
            receipt=world.read(exp/key/'receipt.json')
            assert receipt['outputs'][-1]['raw']==receipt['outputs'][-1]['latest_input']==t
            assert not receipt['outputs'][-1]['uses_future']
            assert receipt['code']==serve.sha(J/'recam/guided.py')
            target=exp/key/f'raw{t:03}.png'
            assert serve.sha(target)==receipt['outputs'][-1]['sha256']
            assert agent.reset(init['token'])==init
            for r,q in rows(sc,src):
                i=q['raw']
                if i>t:break
                if i==t:q['views']['front']['path']=str(target)
                elif r['uniad'].get('diffused_front'):
                    q['views']['front']['path']=str(src/f'raw{i:03}'/'recam.png')
                captures.clear()
                pred=agent.run(q);calls+=1
                if i<t:
                    assert pred['bgr_sha256']==r['uniad']['bgr_sha256'] and pred['plan']==r['plan']
                    assert pred['tracks']==r['uniad']['tracks']
                    continue
                hit,total=hits(sc,r,captures.get('mask'))
                arms[key]=dict(rgb=pred['bgr_sha256'],raw=i,pose=r['state'],plan=pred['plan'],
                    match=check_tracks(sc,i,dict(r,uniad=pred))['match'],hit=hit,total=total,
                    control=controls(sc,seq,r,pred['plan']),receipt=serve.sha(exp/key/'receipt.json'))
                print(key,t,hit,arms[key]['match'],arms[key]['control']['accel'],flush=True)
        a,b=arms.values()
        assert a['pose']==b['pose'] and a['rgb']!=b['rgb'] and a['total']==b['total']
        out.append(dict(raw=t,history_reproduced=t//5,arms=arms,
                 shift_m=np.linalg.norm(np.asarray(a['plan'])-np.asarray(b['plan']),axis=1).tolist()))
    assert out
    world.write(O/(name+'_paired.json'),dict(model=init['weight'],trial=name,source=serve.sha(src/'rollout.json'),
            audit=serve.sha(audit),script=serve.sha(Path(__file__)),frozen=True,applied_actions=0,
            forwards=calls,comparisons=out))

if __name__=='__main__':main(sys.argv[1])
