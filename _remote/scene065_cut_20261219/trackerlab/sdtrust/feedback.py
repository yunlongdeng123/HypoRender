"""Scene 065. Fresh 35K observations at every 2 Hz decision. No future target or object labels are fed to the network."""
import math,fcntl,gc
from layers import *
from slot import slot
from sdvalid.collect import isotropic
import baseline,world as w
from run import Tracker,MODEL
def get(server,case,folder,i,actors):
    path=folder/('raw%03d'%i)
    ticket=server/(folder.parent.name+'_'+case+'_%03d'%i)
    req=[dict(raw=i,actors={k:actors[k] for k in ('ego','a17','a3')},out=str(path))]
    temp=ticket.with_suffix('.sending')
    temp.write_text(json.dumps(req,allow_nan=False))
    temp.replace(ticket.with_suffix('.request'))
    receipt=ticket.with_suffix('.json')
    until=time.monotonic()+190
    while not receipt.exists():
        if time.monotonic()>until:raise TimeoutError(ticket)
        time.sleep(.08)
    info=w.read(receipt)
    if 'error' in info:raise RuntimeError(info)
    assert info['outputs'][0]['sha']==sha(path/'sensor.json')
    s=w.read(path/'sensor.json')
    assert s['actors']==req[0]['actors'] and s['raw']==i and s['checkpoint']==MODEL
    assert s['camera_error']<3e-5 and not s['diffusion']
    return s
def score(p,sc,obs,actor,v,rate,first,iso,folder):
    i=obs['raw']
    pack=real.triplet({k:(Path(c['path']),c['sha256']) for k,c in obs['views'].items()})
    f=dict(raw=i,speed=v,yaw_rate=rate,timestamp_us=round(sc.t[i]*1e6),T_map_ego=sc.rear(i,actor).tolist(),
        rig={k:dict(K=c['K'],T_map_camera=c['T_map_camera']) for k,c in obs['views'].items()},variants={'live':pack})
    if iso:f=isotropic([f],'live',folder)[0]
    if first is None:first=dict(timestamp_us=f['timestamp_us'],T_map_ego=f['T_map_ego'])
    x,r=p.sd.parse(f,'live',first,p.rear)
    assert r['projection_check_px']<.01 and abs(x['ego_status'][6].item()-v)<1e-4
    bank=p.model.head.det_head.instance_bank
    assert (bank.cached_anchor is not None)==(i!=0)
    if p.device=='cuda':slot()
    ans=infer(p,x,r)
    if p.device=='cuda':
        torch.cuda.synchronize();torch.cuda.empty_cache()
    assert i==0 or bank.mask.all().item()
    return first,ans
def drive(p,server,case,folder,limit):
    sc=w.Scene();p.reset()
    tr=Tracker();prev={};rows=[];first=None
    iso=case in ('iso','both')
    ref=w.read(J/'work/sd_live_native/base/rollout.json')['states']
    for i in range(limit+1):
        actors=sc.log[i].copy()
        if i<=10:ego=actors['ego'];v,rate=sc.motion(i)
        actors['ego']=ego
        hits=w.contacts(prev,actors,sc.dims[i])
        row=dict(raw=i,actors={k:actors[k] for k in ('ego','a17','a3')},speed=v,rate=rate,hits=hits,state=w.obj_hash(actors))
        if i==10 and case in ('warm','both'):
            tr.acc=2*(v-sc.motion(9)[0])/(sc.t[10]-sc.t[8])
            tr.steer=math.atan(w.WB*rate/v)
        if i%5==0 or hits or i==limit:
            s=get(server,case,folder,i,actors)
            row['receipt']=sha(folder/('raw%03d'%i)/'sensor.json')
            row['rgb']=[s['views'][k]['rgb_sha256'] for k in ('front_left','front','front_right')]
            if i<=10:assert row['rgb']==ref[i]['sensor']['rgb']
            if not hits and i<limit:
                first,ans=score(p,sc,s,ego,v,rate,first,iso,folder)
                row['plan']=ans.pop('plan')
                row['input']=ans
                if not iso and i<=10:assert ans['image']==ref[i]['sparsedrive']['image_tensor_sha256']
                tr.set_plan(row['plan'],ego,v)
                print('decision',case,i,round(sc.lane(ego),4),round(row['plan'][1][0],4),round(v,3),flush=True)
        if not hits and 10<=i<limit:
            dt=sc.t[i+1]-sc.t[i]
            act=tr.command(ego,v,sc.t[i]-sc.t[i-i%5],dt)
            row['applied']=act
            ego,v,rate=w.advance(ego,v,act['accel'],act['steer'],dt)
        rows.append(row);prev=actors
        w.write(folder/'steps'/('%03d.json'%i),row)
        save(folder.parent/'status.json',dict(case=case,raw=i,decisions=sum('plan' in s for s in rows),hits=hits))
        if hits:break
    diag=baseline.measure(rows,sc,name=case)
    result=dict(case=case,states=rows,weights=p.weight,sensor=MODEL,device=p.device,cut=False,settings=dict(isotropic=iso,
            inherit_controls=case in ('warm','both'),cadence_hz=2,simulation_hz=10),end=i,terminal_hits=hits,
            input_count=sum('plan' in s for s in rows),render_count=sum('rgb' in s for s in rows))
    w.write(folder/'rollout.json',result)
    w.write(folder/'report.json',diag)
    print('completed',case,i,hits,flush=True)
    return result
def main():
    _,device,_,name,srv,*cases=sys.argv
    assert cases and set(cases)<={'baseline','warm','iso','both'}
    assert Path(name).name==name and name not in ('.','..')
    server=D/'state'/srv
    home=J/'work/sdtrust'/name;home.mkdir(exist_ok=True,parents=True)
    with (D/'state/active.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert (server/'ready.json').exists() and not (server/'exit.json').exists()
        if device=='cuda':slot(8)
        p=runtime.Policy('sd',device)
        if device=='cuda':
            torch.cuda.set_per_process_memory_fraction(1872*2**20/torch.cuda.get_device_properties(0).total_memory)
            torch.cuda.empty_cache()
        else:torch.set_num_threads(6)
        result={}
        for case in cases:
            folder=home/case
            if (folder/'report.json').exists():
                res=w.read(folder/'rollout.json')
                assert res['weights']==p.weight and res['case']==case and res['device']==device
            else:
                folder.mkdir()
                res=drive(p,server,case,folder,80)
            result[case]=dict(end=res['end'],contacts=res['terminal_hits'],plans=res['input_count'],renders=res['render_count'],
                              sha=sha(folder/'rollout.json'))
        save(home/'done.json',dict(cases=result,weight=p.weight,device=device,code=sha(Path(__file__))))
if __name__=='__main__':main()
