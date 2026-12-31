"""Same crops, same masks, same pixel selection on the two reconstruction methods."""
import sys,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from score_probes import HERE,cores,maps,e,ROOT,view,record,space,K
import importlib.util
spec=importlib.util.spec_from_file_location('shift_control',HERE/'alignment.py')
alignment=importlib.util.module_from_spec(spec)
spec.loader.exec_module(alignment)
def main():
    space()
    assert e.sha(ROOT/'cohort/keys.json')==K
    keys=[r for r in e.read(ROOT/'cohort/keys.json') if r['group'].startswith('left_')]
    ctx=maps.data()
    os.sched_setaffinity(0,{cores[-1]})
    alignment.cv2.setNumThreads(1)
    rows=[]
    for r in keys:
        gt,pred,body,core,valid,lp=view(ctx,r['actor'],r['raw'])
        s={k:alignment.probe(gt,pred(k),body,core) for k in ['G10','Omni40']}
        for k in ['ok','n','n_by_fold']:assert s['G10'][k]==s['Omni40'][k]
        if s['G10']['ok']:assert s['G10']['grad_gt']==s['Omni40']['grad_gt']
        rows.append(dict(raw=r['raw'],actor=r['actor'],group=r['group'],**s))
    assert len(rows)==150
    record(HERE/'alignment.json',dict(keys=K,inputs=ctx[-1]['inputs'],source=e.sha(Path(__file__)),
        alignment=e.sha(HERE/'alignment.py'),reader=e.sha(HERE/'score_probes.py'),rows=rows))
if __name__=='__main__':main()
