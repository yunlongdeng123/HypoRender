"""Local vs. rigid translation on matched G10 and Omni40 cores."""
import sys,os
from pathlib import Path
H=Path(__file__).resolve().parent
sys.path[:0]=[str(H),str(H.parent/'s1_mechanism_20261231')]
import localwarp as w
from score_probes import maps,cores,e,view,space,ROOT,K
from build_runtime import save
def main():
    space()
    assert e.sha(ROOT/'cohort/keys.json')==K
    ctx=maps.data()
    os.sched_setaffinity(0,{cores[5%len(cores)]})
    w.cv2.setNumThreads(1)
    rows=[]
    for r in e.read(ROOT/'cohort/keys.json'):
        if r['group'] not in ['left_only','left_paired']:continue
        gt,pred,body,core,valid,prior=view(ctx,r['actor'],r['raw'])
        tests={k:w.probe(gt,pred(k),body,core) for k in ['G10','Omni40']}
        for field in ('ok','n','tiles'): assert tests['G10'][field]==tests['Omni40'][field]
        rows.append(dict(actor=r['actor'],raw=r['raw'],group=r['group'],**tests))
    rows.sort(key=lambda r:(r['actor'],r['raw']))
    assert len(rows)==150
    result={}
    for g in ['left_only','left_paired']:
        actors=sorted({r['actor'] for r in rows if r['group']==g})
        result[g]={}
        for a in ['all']+actors:
            result[g][a]={k:w.aggregate([dict(**r[k],actor=r['actor'],raw=r['raw']) for r in rows if r['group']==g and a in ('all',r['actor'])]) for k in ['G10','Omni40']}
        print(g,result[g]['all']['G10'])
    save(ROOT/'probe_v2/local.json',dict(source=e.sha(Path(__file__)),module=e.sha(H/'localwarp.py'),
        reader=e.sha(H.parent/'s1_mechanism_20261231/score_probes.py'),keys=K,inputs=ctx[-1]['inputs'],
        protocol=w.METHOD,rows=rows,summary=result))
if __name__=='__main__':main()
