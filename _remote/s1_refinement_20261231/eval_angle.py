"""Verify the direction/time controls with the same evaluator."""
import time,os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from evaluate import maps,cores,e,OUT,ROOT,space,K,evaluate
def main():
    space()
    keys=[r for r in e.read(ROOT/'cohort/keys.json') if r['group']=='left_only']
    assert len(keys)==75 and e.sha(ROOT/'cohort/keys.json')==K
    ctx=maps.data()
    sys.path.insert(0,str(e.H/'init_eval'))
    import photo as ph
    assert ph.vis.WEIGHTS==ctx[-1]['weights']
    net=ph.vis.network()
    os.sched_setaffinity(0,{cores[0]})
    todo={OUT/('angle_left_only_'+r['actor']+'.json') for r in keys}
    assert len(todo)==4
    end=time.monotonic()+1300
    with ph.torch.no_grad():
        while todo:
            for f in sorted(p for p in todo if p.exists() and time.time()-p.stat().st_mtime>1):
                evaluate(f,keys,ctx,net,ph);todo.remove(f)
            if todo:
                assert time.monotonic()<end
                time.sleep(4)
    assert not ph.torch.cuda.is_initialized()
if __name__=='__main__':main()
