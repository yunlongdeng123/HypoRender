"""Audit paired recam/guided.py outputs against the corresponding cameras in diff115.
Use 'python -B guided_audit.py <recam experiment>' in the drivingeditor CPU environment.
All measurements are offline. No controller or world state is modified.
"""
from check import M,J,FR,SIDE,CAM,B,H,Checks,run_one,sha,read,rnd,save,summarize
from pathlib import Path
import sys,cv2,numpy as np
import argparse
sys.path.insert(0,str(J))
from recam.guided import pairs,pixels

def validate(root):
    receipts={}
    for key in ('control','source'):
        p=root/key/'receipt.json'
        proof=read(p)
        receipts[key]=proof
        assert proof['source']==key and proof['actions']==0 and proof['offline']
        assert proof['code']==sha((J/'recam/guided.py').read_bytes())
    a,b=receipts.values()
    assert all(a[k]==b[k] for k in ('model','variant','steps','grid','seed','weights','code','qwen_receipt'))
    q=J/'fullq'/a['variant']
    assert a['qwen_receipt']==sha((q/'summary.json').read_bytes())
    idx=int(root.name[3:])
    entries=list(pairs(q,idx,len(a['outputs'])))
    assert len(entries)==len(b['outputs'])==len(a['inputs'])==len(b['inputs'])
    for n,item in enumerate(entries):
        i=item['raw']
        cases={}
        for key,r in receipts.items():
            src=r['inputs'][n]
            gen=r['outputs'][n]
            assert gen['raw']==i==src['raw'] and gen['latest_input']==idx and gen['uses_future']==(i<idx)
            assert src['source']==sha(item[key].read_bytes())
            assert src['condition']==item['condition_sha256'] and src['sensor']==item['sensor']
            cases[key]={FR:dict(raw=i,path=str((root/key/f'raw{i:03}.png').relative_to(J)),
                    sha256=gen['sha256'],input_sha256=sha(item['control'].read_bytes()),
                    recam_receipt=sha((root/key/'receipt.json').read_bytes()),future=gen['uses_future'])}
        yield i,cases,item

def spill(keys,i,src,d):
    # Pixels outside the projected target box can change after ReCam even
    # if the upstream crop only changes a17. Measure, do not assume causality.
    x,y,u,v=d['target'][FR]['box']
    box=np.zeros((H,B),bool)
    box[y:v,x:u]=True
    images={k:pixels(J/ext[FR]['path']).astype('f') for k,ext in keys.items()}
    prior=(pixels(src['source'])!=pixels(src['control'])).any(-1)
    front=np.abs(images['control']-images['source']).mean(2)
    edge=np.zeros_like(box)
    edge[:,:64]=edge[:,-64:]=True
    return dict(raw=i,qwen_outside_box_px=int(prior[~box].sum()),
                recam_AB_inside_box_mae=rnd(front[box].mean()),recam_AB_outside_box_mae=rnd(front[~box].mean()),
                recam_AB_outer64_mae=rnd(front[edge].mean()))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('name')
    a=p.parse_args()
    assert a.name.isidentifier()
    source=J/'recam'/a.name
    out=M/('guided_'+a.name)
    runs=sorted(source.glob('end[0-9][0-9][0-9]'))
    assert runs
    reader=Checks()
    rows=dict(control=[],source=[])
    delta=[]
    geometry=dict(control=[],source=[])
    for run in runs:
        for i,cases,src in validate(run):
            for key,ext in cases.items():
                d=run_one(reader,'diff115',i,out/run.name/key,ext)
                d['latest_raw']=int(run.name[3:])
                d['uses_future']=ext[FR]['future']
                rows[key].append(d)
                if (J/'fullq/masks'/f'raw{i:03}').is_dir():
                    import depth
                    geometry[key].append(depth.measure(i,ext))
            delta.append(spill(cases,i,src,d))
    summary={k:summarize(x) for k,x in rows.items()}
    depths={k:depth.combined(v) for k,v in geometry.items() if v}
    report=dict(geometry=geometry,depth_summary=depths,depth_script=sha((M/'depth.py').read_bytes()),script=sha(Path(__file__).read_bytes()),audit_script=sha((M/'check.py').read_bytes()),
        recam_experiment=a.name,summary=summary,rows=rows,paired_delta=delta,policy_replayed=False,
        scope='Offline fixed points. Both sides are the actual 35K cleanup frames. Only the front is diffused and corrected.')
    save(out/'metrics.json',report)
    print(summary,delta)

if __name__=='__main__':main()
