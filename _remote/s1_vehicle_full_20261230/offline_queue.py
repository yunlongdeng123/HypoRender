"""Queue with the existing remote cache for OmniRe and separate CPU affinity."""
import os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sequence as s
initial=s.run
def run(q,task,args,where=None):
    if task=='Omni40':
        assert args==['./render_omni597.py','--gpu']
        args=[s.T,'-IBu','omni_offline.py','--gpu']
    return initial(q,task,args,where)
score=s.score
def separate(q,tag):
    cores=sorted(os.sched_getaffinity(0))
    try:
        if len(cores)>2:os.sched_setaffinity(0,{cores[-3]})
        score(q,tag)
    finally:
        os.sched_setaffinity(0,set(cores))
s.run=run
s.score=separate
if __name__=='__main__':s.main()
