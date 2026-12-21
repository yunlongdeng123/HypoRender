"""Offline only. Score the six-mode records on CPU in the original anchor coordinates."""
import sys,json
from pathlib import Path
import oracle
import torch
D=Path(__file__).resolve().parent
def score(folder):
    out=folder/'scores'
    out.mkdir(exist_ok=True)
    failures=[]
    for src in sorted(folder.glob('*/complete.json')):
        arm=src.parent.name
        if not arm.endswith(('plain','ref')):continue
        scene=json.loads(src.read_bytes())['arm']
        dest=out/(arm+'.json')
        if dest.exists():
            ref=json.loads(dest.read_bytes())
            assert ref['script']==oracle.sha(oracle.D/'oracle.py') and ref['complete_sha']==oracle.sha(src)
            continue
        result=oracle.analyse(src.parent,scene if scene in ('base','L1') else 'log')
        with dest.open('x') as f:
            json.dump(result,f,sort_keys=True,separators=(',',':'),allow_nan=False)
        print(arm,result['exact_replay'],result['archived_max_abs_diff_m'],result['summary']['joint']['cleared'])
if __name__=='__main__':
    for fn in sys.argv[1:]: score(D/fn)
