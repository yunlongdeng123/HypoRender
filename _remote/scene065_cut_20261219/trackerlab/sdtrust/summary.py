"""Reduce P0 receipts into a standalone diagnostics page payload. No model assets."""
import numpy as np,json,sys,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent;J=D.parents[1]
sys.path.insert(0,str(J))
import world as w
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def shrink(v):
    if isinstance(v,dict):return {k:shrink(x) for k,x in v.items()}
    if isinstance(v,(np.ndarray,list,tuple)):return [shrink(x) for x in v]
    if isinstance(v,(np.floating,float)):return round(float(v),7)
    return v
def main(root):
    paths={k:D/(k+'.json') for k in ('dynamics','baseline','official','live')}
    paths.update({k:root/f/'done.json' for k,f in dict(probe='probe03',reference='reference01',history='sequence01',time='time01',cpu='port01').items()})
    paths['ready']=root/'server05/ready.json'
    obj={k:w.read(p) for k,p in paths.items()}
    assert len({obj[k]['weight'] for k in ('history','time','probe','reference','cpu')}|{obj['live']['done']['weight']})==1
    assert obj['official']['n_same_image']==obj['official']['n']==108
    assert obj['ready']['validation'].startswith('4x3')
    for k,v in [('history','compare'),('time','exposure'),('probe','layers'),('reference','layers')]:
        assert obj[k]['code']==digest(D/(v+'.py'))
    sc=w.Scene()
    d=obj['dynamics']
    results={k:[v['all'][t]['fde_m'] for t in ('0.5s','1s','3s')] for k,v in d['cases'].items()}
    hist={}
    for case in ('repeat','official','collated'):
        items=[r[case] for r in obj['history']['rows']]
        hist[case]=dict(ade=np.mean([r['ade'] for r in items]),peak=max(r['ade'] for r in items),
                    right_mae=np.mean([abs(r['right_1s']) for r in items]),
                    layer={k:max(r['layer'][k]['max'] for r in items) for k in items[0]['layer']})
        assert all(hist[case]['layer'][k]==0 for k in ('image','backbone','neck'))
    probes={key:np.mean([r['changes'][key]['mean_m'] for r in obj['probe']['rows']]) for key in obj['probe']['rows'][0]['changes']}
    times={}
    for key in ('repeat','same','change','rig_sync'):
        deltas=np.array([np.array(r[key]['plan'])-r['current']['plan'] for r in obj['time']['rows'] if key in r])
        times[key]=dict(ade=np.linalg.norm(deltas,axis=2).mean(),right_mae=abs(deltas[:,1,0]).mean(),decisions=len(deltas))
    live=obj['live']['live']
    data={k:dict(first=z['report']['first'],contact=z['independent']['first'],series=z['series'],
                 controls=z['controls'],samples=z['plans'],views=z['receipts']*3) for k,z in live.items()}
    first=[]
    for i in range(10,51,5):
        pose=np.array(sc.log[i]['ego'])
        rear=pose[:2]-w.ARM*w.unit(pose[2])
        rot=w.rot(pose[2])
        def rf(origin):
            x,y=(sc.poses[i+10,:2,3]-origin)@rot
            return [-y,x]
        true=rf(sc.poses[i,:2,3]);flat=rf(rear)
        actual=obj['history']['rows'][i//5]
        assert actual['raw']==i
        raw=w.read(J/'work/sdtrust'/Path(obj['live']['root']).name/'baseline/steps'/('%03d.json'%i))
        first.append(dict(raw=i,true_rear=true,planar_rear=flat,excess_m=float(np.linalg.norm(rear-sc.poses[i,:2,3])),
                          real_log_pose=actual['plan'][1],live=raw['plan'][1]))
    count=sum(x['samples'] for x in data.values())+sum(obj[k]['calls'] for k in ('probe','reference','time','history'))
    summary=dict(sha256={k:digest(p) for k,p in paths.items()},gpu=count,history=hist,probe=probes,time=times,
        dynamics=results,live=data,columns=obj['live']['columns'],reference=first,
        controls={k:dict(hit=z['hit'],common=z['summary']['common'],last=z['summary']['end_raw']) for k,z in obj['baseline']['cases'].items()})
    data=json.dumps(shrink(summary),ensure_ascii=False,allow_nan=False,separators=(',',':'))
    (D/'trust_data.js').write_text('const TRUST='+data+';\n')
    print(count,first[0],len(data))
if __name__=='__main__':main(D/'state')
