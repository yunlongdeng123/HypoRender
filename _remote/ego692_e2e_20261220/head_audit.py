"""Measure UniAD's planning head before/after its native inference-only optimizer."""
from policy import BASE, sha, random, np, torch, SEED, load, open_model, check_plan, json
from pathlib import Path
import importlib
def main():
    random.seed(SEED)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    m,off=open_model('uniad','cuda')
    conv=importlib.import_module('drive_uniad').trajectory
    head=m.model.module.planning_head
    assert head.use_col_optim
    old=head.collision_optimization
    rows=[]
    def compare(plan,occ):
        inp=plan[0].detach().cpu().numpy().copy()
        result=old(plan,occ)
        rows.append(dict(pre=(conv(inp)-off).tolist(),pixels=int(torch.count_nonzero(occ).item())))
        return result
    head.collision_optimization=compare
    ref=BASE/'gpu/pilot1/uniad/0.json'
    source=json.loads(ref.read_bytes())
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    random.seed(SEED)
    for i,s in enumerate(source['steps']):
        raw=s['raw']
        assert sha(BASE/'full'/f'raw{raw:03d}.json')==s['packet']
        _,xy=check_plan(m.predict_action(*load(raw,BASE/'full')),off)
        assert len(rows)==i+1
        delta=np.linalg.norm(xy-s['xy'],axis=1).max()
        rows[-1].update(raw=raw,post=xy.tolist(),replay_delta=float(delta),packet=s['packet'])
        print(raw,round(rows[-1]['pre'][0][0],3),round(float(xy[0][0]),3),round(float(delta),6),flush=True)
    assert max(r['replay_delta'] for r in rows)<.05
    with (BASE/'gpu/heads.json').open('x') as f:
        json.dump(dict(rows=rows,source_sha=sha(ref),script=sha(Path(__file__))),f,indent=2,allow_nan=False)
if __name__=='__main__':main()
