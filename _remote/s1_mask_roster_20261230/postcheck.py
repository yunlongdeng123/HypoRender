"""Check the two right-view camera tracks after the discovery via 3D returns."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from validate import *
ids={'6737586f-ea49-473d-bf2f-e423cd19cdc7':3,'12f4bbe6-53ee-4941-b0d3-b644c4bdc486':8}
def run():
    r={}
    for name,sub,key in [('original','fusion','rectified'),('sides','sides','sides')]:
        q=tl.check_candidate(M/sub,key=key,id_map=ids)['strict']
        r[name]={k:q['by_actor'][k] for k in ['a2','a7']}
        print(name,r[name],flush=True)
    assert r['original']['a2']['support']==r['sides']['a2']['support']==4919
    assert r['original']['a7']['correct']==r['sides']['a7']['correct']==68973
    assert r['sides']['a2']['correct']==4903
    save(HERE/'postcheck.json',dict(after_discovery=True,source=sha(Path(__file__)),evidence=sha(HERE/'focus_camera.json'),tracks=ids,results=r))
if __name__=='__main__':run()
