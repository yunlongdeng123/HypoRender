"""Release only a complete four-frame candidate if both geometry checks pass at every timestamp."""
from pathlib import Path
import json,hashlib
import numpy as np
from PIL import Image
D=Path(__file__).resolve().parent
def read(p): return json.loads(p.read_bytes())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def choose(upper='anchor'):
    rows=[]
    for i in (45,60,75,95):
        stem='raw%03d'%i
        with Image.open(D/'fixed'/(stem+'_support.png')) as f:
            mask=np.asarray(f)>0
        case=upper if mask[-1].any() else 'pe'
        rec=next(o for o in read(D/case/'summary.json')['outputs'] if o['raw']==i)
        qa=next(o for o in read(D/case/'geometry.json')['frames'] if o['raw']==i)
        assert rec['clipped']==mask[-1].any()
        assert rec['steps']==8 and qa['forward_calls']==8
        src=Path(rec['path'])
        assert sha(src)==rec['sha256']
        orig=Path(read(D/case/(stem+'.json'))['source'])
        assert sha(orig)==rec['source_sha256']
        with Image.open(src) as after, Image.open(orig) as before:
            changes=np.any(np.asarray(after)!=np.asarray(before),axis=2)
        assert not changes[~mask].any()
        rows.append(dict(raw=i,route=case,selected=bool(rec['applied'] and qa['passes_both']),
                         observation=str(src),sha256=rec['sha256'],pre_sha256=rec['source_sha256'],
                         geometry=qa,owner_changes=int(changes.sum()),outside_changes=0,
                         model_prediction_sha256=rec['prediction_sha256'],prompt_binding=rec['binding']))
    result=dict(scope='4 sparse pre-crash frames',all_pass=all(o['selected'] for o in rows),frames=rows)
    path=D/('conditional_'+upper+'.json')
    path.write_text(json.dumps(result,indent=2)+'\n')
    print(path,result['all_pass'])
if __name__=='__main__': choose()

