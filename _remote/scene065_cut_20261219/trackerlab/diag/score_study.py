"""Score paired branches without comparing confidence magnitudes between different networks."""
import json,sys
import numpy as np
from launch_study import validated, D, T, sha, read, write, NAMES, PHASES
from sweep import TIMES,GAPS

def stats(pairs):
    """Missing near candidates count as zeros only for local confidence. Pair errors require both."""
    errors=[b['error_m']-a['error_m'] for a,b in pairs if a['within'] and b['within']]
    local=[b['local']-a['local'] for a,b in pairs]
    return dict(n=len(pairs),hits=[sum(int(pair[j]['hit']) for pair in pairs) for j in (0,1)],
        lost=sum(int(a['hit'] and not b['hit']) for a,b in pairs),
        recovered=sum(int(b['hit'] and not a['hit']) for a,b in pairs),
        mean_delta_local=float(np.mean(local)) if local else None,
        mean_abs_delta_local=float(np.mean(np.abs(local))) if local else None,
        paired_centers=len(errors),error_delta_m=float(np.mean(errors)) if errors else None)

def image(rows,model,synthetic=False):
    table={(r['raw'],r['mode'],r['name']):r for r in rows}
    assert len(table)==len(rows)
    out={}
    for i in TIMES:
        for mode in ('warm','cold'):
            a=table[i,mode,'actual']
            for name in ['detail','sham','nine','tone','clean','copy']:
                b=table.get((i,mode,name))
                if not b:
                    assert (name=='nine' and i!=75) or (mode=='cold' and name in ('copy','clean','tone'))
                    continue
                assert (a['bgr']==b['bgr'])==(name=='copy')
                out.setdefault(mode+'_'+name,[]).append((a['a17'],b['a17']))
        if model!='sd':
            for prev,after in [('warm','split'),('warm','without_bev'),('without_bev','without_bev_split'),
                               ('split','without_bev_split')]:
                a,b=[table[i,m,'actual'] for m in (prev,after)]
                assert a['bgr']==b['bgr']
                if not synthetic:
                    for r in (a,b):
                        # prev_bev records availability before the intervention. Check actual use at TSA.
                        assert r['prev_bev'] and r['temporal']['history']==(not r['mode'].startswith('without_bev'))
                        assert r['temporal']['split']==r['mode'].endswith('split')
                        assert len(r['encoder']['layers'])==6
                out.setdefault(prev+'_to_'+after,[]).append((a['a17'],b['a17']))
    return {k:stats(pairs) for k,pairs in out.items()}

def distances(rows):
    probe=read(D/'range_probe.json')['rows']
    projection={(r['raw'],r['name']):r['projection']['front']['fraction'] for r in probe}
    by={(r['raw'],r['mode'],r['name']):r for r in rows}
    assert len(by)==len(rows)==68
    out={}
    for mode in ('cold','warm'):
        d={}
        for gap in GAPS:
            name='gap%02d'%gap
            group=[by[i,mode,name] for i in TIMES]
            assert all(abs(r['gap_m']-gap)<1e-6 for r in group)
            d[name]=dict(hits=sum(int(r['a17']['hit']) for r in group),
                         local=[r['a17']['local'] for r in group],
                         fraction=[projection[i,name] for i in TIMES])
        pairs=[(by[i,mode,'gap12']['a17'],by[i,mode,'gap06']['a17']) for i in TIMES
               if min(projection[i,k] for k in ('gap06','gap12'))>=.999]
        out[mode]=dict(by_gap=d,full_hull_12_to_6m=stats(pairs))
    return out

def domain(rows):
    lut={(r['raw'],r['mode']):r for r in rows}
    assert len(lut)==len(rows)==130
    summary={}
    for phase in (0,4):
        for alias,begin,end in [('a17',40,65),('a3',75,115),('a9',95,130)]:
            for mode in ('switch','native'):
                pairs=[]
                for i in range(phase+begin,phase+end+1,5):
                    if (i,mode) not in lut:continue
                    a,b=lut[i,'real'],lut[i,mode]
                    assert a['bgr']!=b['bgr'] and a[alias]['visible']==b[alias]['visible']
                    if a[alias]['visible']:pairs.append((a[alias]['match'],b[alias]['match']))
                summary[f'phase{phase}_{alias}_{mode}']=stats(pairs)
    return summary

def score(root):
    seal=read(D/'precheck.json')
    summary={}
    for phase,fn in [('image',image),('range',distances),('log',domain)]:
        runs={name:validated(phase,name,root/phase/name,seal)['observations'] for name in NAMES}
        ref=None
        for name,rows in runs.items():
            stamps=[(r['raw'],r['mode'],r.get('name'),r['bgr']) for r in rows if r['mode'] in
                    ('real','native','switch','warm','cold','restore')]
            if ref is None:ref=stamps
            assert stamps==ref
            summary.setdefault(name,{})[phase]=fn(rows,name) if phase=='image' else fn(rows)
    for name in NAMES:
        runs=[validated(stage,name,root/stage/name,seal) for stage in ('image','prefix')]
        assert runs[0]['boot']==runs[1]['boot'] and runs[0]['weight']==runs[1]['weight']
        assert [q['bgr'] for q in runs[0]['history'][12:15]]==[q['bgr'] for q in runs[1]['history']]
        reference,short=[{(x['mode'],x['name']):x for x in r['observations'] if x['raw']==75} for r in runs]
        summary[name]['prefix']={}
        for k,b in short.items():
            a=reference[k]
            assert a['bgr']==b['bgr']
            summary[name]['prefix']['_'.join(k)]=stats([(a['a17'],b['a17'])])
    return dict(models=summary,source=sha(D/'precheck.json'),
        results={s:{m:sha(root/s/m/'complete.json') for m in NAMES} for s in [*PHASES,'prefix']},
        archive='fixed_observation_replay',actions_applied=0)

def test():
    from precheck import Dry,cut,logged
    for name in NAMES:
        p=Dry(name)
        assert image(cut(p,'image',None,stub=True)['observations'],name,True)['warm_detail']['n']==4
        assert distances(cut(p,'range',None,stub=True)['observations'])['cold']['full_hull_12_to_6m']['n']>0
        assert domain(logged(p,None)['observations'])['phase0_a17_native']['n']>0
    a=dict(hit=True,within=True,local=.7,error_m=.5)
    b=dict(hit=False,within=False,local=0,error_m=10.)
    stat=stats([(a,b),(a,a),(b,a)])
    assert stat['paired_centers']==1 and stat['lost']==stat['recovered']==1
    print('routing/scoring tests passed (no model calls)')

if __name__=='__main__':
    if sys.argv[1:] == ['--selftest']:test()
    else:
        root=D/'gpu'/sys.argv[1]
        assert root.resolve().parent==D/'gpu'
        write(root/'summary.json',score(root))
