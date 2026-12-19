"""Synchronous one-way observation and delayed apply, 10 Hz world, 2 Hz policies."""
import sys,os,time,subprocess,select,argparse
from world import *

CAMS=('front_left','front','front_right')
TARGETS=('ego','a17','a3')
MODEL='1430ef8bcf1d4791980d3bb15fb8a1225addb8e0a83f9dce46dfb36cecdebc33'
class Service:
    def __init__(self,name,folder,script='launch.sh'):
        self.name=name
        self.fp=(folder/(name+'.log')).open('ab')
        self.proc=subprocess.Popen(['bash',script],cwd=ROOT/name,stderr=self.fp,
                                   stdout=subprocess.PIPE,stdin=subprocess.PIPE,text=True,bufsize=1)
    def call(self,row):
        self.proc.stdin.write(json.dumps(row,allow_nan=False)+'\n');self.proc.stdin.flush()
        if not select.select([self.proc.stdout],[],[],220)[0]:raise TimeoutError(self.name)
        line=self.proc.stdout.readline()
        if not line:raise RuntimeError('service stopped: '+self.name)
        data=json.loads(line)
        if not data.get('ok'):raise RuntimeError((self.name,data))
        return data
    def close(self):
        try:self.proc.stdin.close();self.proc.wait(timeout=15)
        except Exception:self.proc.terminate()
        self.fp.close()

def snapshot(x):return {k:x[k] for k in TARGETS}
def render(sensor,folder,i,world):
    out=folder/f'raw{i:03}'
    req=dict(raw=i,actors=snapshot(world),out=str(out))
    previous=folder.parent.parent/sensor.resume/folder.name/out.name if sensor.resume else None
    if previous and previous.exists():
        proof=read(previous/'sensor.json')
        assert sensor.clean==('road_atlas' in proof)
        assert proof['actors']==req['actors'] and proof['raw']==i
        # Reuse only observations of an exactly replayed state, with immutable source hashes.
        receipt=h((previous/'sensor.json').read_bytes())
        out.mkdir()
        for cam in CAMS:
            orig=previous/(cam+'.png');link=out/orig.name
            os.link(orig,link)
            proof['views'][cam]['path']=str(link)
        proof['reused_from']=str(previous)
        proof['parent_sha256']=receipt
        write(out/'sensor.json',proof)
        proof.update(seconds=0.,receipt_sha256=h((out/'sensor.json').read_bytes()))
    else:
        proof=sensor.call(req)
    assert proof['raw']==i and proof['actors']==req['actors'] and proof['checkpoint']==MODEL
    assert not proof['diffusion'] and set(proof['views'])==set(CAMS)
    for c,v in proof['views'].items():
        p=Path(v['path'])
        assert p==out/(c+'.png') and h(p.read_bytes())==v['sha256']
    return proof
def describe(proof):
    return dict(rgb=[proof['views'][c]['rgb_sha256'] for c in CAMS],
        px={k:[proof['views'][c]['owner_px'][k] for c in CAMS] for k in ('a17','a3','a9')},
        camera_error=proof['camera_error'],rig_error=proof['rig_error'],
        seconds=proof['seconds'],receipt=proof['receipt_sha256'],renderer=proof['renderer'])
def sense(scene,i,proof,ego,v,rate):
    # No depth, labels, poses of others, intervention names or SMART decisions.
    return dict(op='step',raw=i,timestamp=scene.t[i],speed=v,yaw_rate=rate,
       T_map_ego=scene.rear(i,ego).tolist(),
       views={c:{k:proof['views'][c][k] for k in ('path','K','T_map_camera')} for c in CAMS})

class Tracker:
    """Hold a local 1.5s target; recompute tracking each 100ms. Only plan and ego measurements."""
    def __init__(self):
        self.acc=self.steer=0.
    def set_plan(self,points,pose,v):
        p=np.array(points,float)
        if p.shape!=(6,2) or not np.isfinite(p).all():raise ValueError('invalid plan')
        # Planner uses right/forward axes at rear axle. Map only the planned points.
        self.track=np.stack([p[:,1],-p[:,0]],1)
        self.start=np.array(pose[:2])-ARM*unit(pose[2])
        self.rot=rot(pose[2])
        self.initial=v
    def command(self,pose,v,elapsed,dt):
        here=(np.array(pose[:2])-ARM*unit(pose[2])-self.start)@self.rot
        tt=np.array([.5,1.,1.5])-elapsed
        # Weighted estimate of the constant acceleration needed to reach planned positions.
        rel=self.track[:3,0]-here[0]-tt*v
        w=np.array([1.,.65,.25])
        g=.5*tt**2
        desired=float(np.dot(w*g,rel)/(np.dot(w,g*g)+.04))
        target=self.track[1]-here
        p=target@self.rot.T@rot(pose[2])
        angle=math.atan2(2*WB*p[1],max(16.,p@p)) if p[0]>.5 else 0.
        self.steer=float(np.clip(angle,max(-.40,self.steer-.35*dt),min(.40,self.steer+.35*dt)))
        self.acc=float(np.clip(desired,max(-6.,self.acc-6.*dt),min(2.5,self.acc+6.*dt)))
        return dict(accel=self.acc,steer=self.steer,desired=desired,angle=angle)

def rollout(scene,services,directory,label,end,seed=17,mode='model',play=None,ego_history=None,delay=10,all_views=False):
    dest=directory/label;dest.mkdir()
    sensor,driver,smart=services
    level=label.split('_')[0]
    assert level in ('base','L1','L2','L3') and 10<=end<=115 and delay%5==0
    is_smart=level in ('L2','L3')
    if driver:
        init=driver.call(dict(op='reset',token=h((str(directory)+label).encode())[:24]))
        assert init['plan_axes']=='right_forward_m' and init['dt_s']==.5
        write(dest/'driver.json',init)
    tracker=Tracker();rows=[];history=[];commands={}
    prev=None; collision=None
    for i in range(end+1):
        actors=scene.log[i].copy()
        if i<=10:ego=actors['ego'];v,rate=scene.motion(i)
        actors['ego']=ego
        if level in ('L1','L2'):actors['a17']=scene.cut[i].tolist()
        if i in commands:actors.update(commands[i])
        if is_smart and i>10:assert i in commands
        history.append(dict(raw=i,actors=snapshot(actors)))
        hits=contacts(prev,actors,scene.dims[i])
        if hits:collision=[i,hits]
        row=dict(raw=i,time_s=scene.t[i],speed=v,rate=rate,state=obj_hash(actors),actors=snapshot(actors),hits=hits,**scene.metrics(i,actors))
        rows.append(row)
        decide=i%5==0 and i<end and not hits
        if sensor and (all_views or i%5==0 or hits or i==end):
            proof=render(sensor,dest,i,actors)
            row['sensor']=describe(proof)
        if decide and driver:
            packet=sense(scene,i,proof,ego,v,rate)
            answer=driver.call(packet)
            assert answer['raw']==i and answer['speed']==v
            if driver.pose:assert answer['pose_check']['max_error']<1.e-4
            row['plan']=answer['plan']
            row['uniad']={k:a for k,a in answer.items() if k!='plan'}
            tracker.set_plan(row['plan'],ego,v)
        if not hits and i<end:
            if decide and is_smart and i>=10:
                context=history[-11:]
                if ego_history is not None:
                    context=[dict(raw=r['raw'],actors=dict(r['actors'],ego=ego_history[r['raw']]['actors']['ego'])) for r in context]
                name=level if i>=delay else 'L2'
                result=smart.call(dict(level=name,history=context,seed=seed))
                assert result['raw']==i and result['history_range']==[i-10,i]
                assert [r['raw'] for r in result['steps']]==list(range(i+1,i+6))
                for step in result['steps']:
                    assert set(step['actors'])==({'a3'} if name=='L2' else {'a3','a17'})
                    commands[step['raw']]=step['actors']
                row['smart']={k:a for k,a in result.items() if k!='steps'}
            if i>=10:
                dt=scene.t[i+1]-scene.t[i]
                if driver:
                    row['control']=tracker.command(ego,v,scene.t[i]-scene.t[i-i%5],dt)
                if play is not None:
                    cmd=play[i]['applied']
                elif mode=='model':cmd=row['control']
                elif mode in ('brake','coast'):
                    cmd=dict(accel=-3. if mode=='brake' and i>=30 else 0.,steer=0.)
                else:raise ValueError(mode)
                row['applied']=cmd
                ego,v,rate=advance(ego,v,cmd['accel'],cmd['steer'],dt)
        if sensor and sensor.resume:
            old=directory.parent/sensor.resume/label/'states'/('%03d.json'%i)
            if old.exists():
                ref=read(old)
                for key in ('state','rate','speed','plan','applied','smart'):
                    if key in ref:assert ref[key]==row[key],(label,i,key)
                if 'uniad' in ref:assert row['uniad']['bgr_sha256']==ref['uniad']['bgr_sha256']
                row['replayed']=h(old.read_bytes())
        write(dest/'states'/('%03d.json'%i),row)
        if i%5==0 or hits:print(label,i,round(row['speed'],2),round(row['gap_m'],2),round(row['a17_to_lane_m'],2),round(row.get('applied',{}).get('accel',0),2),hits,flush=True)
        if hits:break
        prev=actors
    trace=dict(label=label,mode=mode,seed=seed,collision=collision,states=rows,
        controllers=dict(ego='playback' if play is not None else mode,a17='log' if level=='base' else 'intent_smart' if level=='L3' else 'fixed',a3='smart' if is_smart else 'log'),
        substitute_ego_history=ego_history is not None,intent_start=delay if level=='L3' else None,
        raw_35k=bool(sensor),diffusion=False,checkpoint=MODEL,source=TRACK)
    repaired=[row['raw'] for row in rows if 'diffused_front' in row.get('uniad',{})]
    if repaired:
        trace.update(diffusion=True,recam_raw=repaired,scope='front at policy ticks, 10Hz pre-diffusion frames retained')
    write(dest/'rollout.json',trace)
    return rows

def main():
    p=argparse.ArgumentParser()
    p.add_argument('job',choices=['sensor','people','loop'])
    p.add_argument('run');p.add_argument('--end',type=int,default=80)
    p.add_argument('--levels',default='base,L1,L2,L3');p.add_argument('--seed',type=int,default=17)
    p.add_argument('--all-views',action='store_true');p.add_argument('--counter',action='store_true')
    p.add_argument('--clean',action='store_true',help='Optional causal repair of the vacated footprint')
    p.add_argument('--late',action='store_true',help='Also test L3 with intent issued at raw030')
    p.add_argument('--log-context',action='store_true',help='Ablate actual ego history only at SMART input')
    p.add_argument('--pose',action='store_true',help='Bridge UniAD previous BEV to measured ego delta')
    p.add_argument('--v101',action='store_true',help='Use the matched UniAD stage-2 model and measured pose')
    p.add_argument('--resume',help='Replay and check the original world and recurrent models from raw000')
    a=p.parse_args()
    if a.v101:a.pose=True
    s=Scene();d=ROOT/'work'/a.run;d.mkdir(parents=True)
    start=time.time()
    codes={str(path.relative_to(ROOT)):h(path.read_bytes()) for path in
        [Path(__file__),ROOT/'world.py']+[p for f in ('sensor','smart','uniad') for p in (ROOT/f).glob('*')
        if p.suffix in ('.py','.sh') and p.name!='planning101.py'] if path.exists()}
    write(d/'settings.json',dict(args=vars(a),codes=codes))
    jobs=[]
    def load(name):
        script='clean.sh' if a.clean and name=='sensor' else 'launch_pose.sh' if a.pose and name=='uniad' else 'launch.sh'
        if a.v101 and name=='uniad':script='launch_pose101.sh'
        jobs.append(Service(name,d,script));jobs[-1].pose=a.pose
        return jobs[-1]
    try:
        sensor=load('sensor') if a.job!='people' else None
        if sensor:
            sensor.resume=a.resume;sensor.clean=a.clean
            if a.resume:
                assert Path(a.resume).name==a.resume
                ancestor=read(d.parent/a.resume/'export/checks.json')['settings']['args']
                for key in ('job','seed','clean','v101','pose'):
                    assert ancestor.get(key,False)==getattr(a,key)
        driver=load('uniad') if a.job=='loop' else None
        smart=load('smart') if a.job!='sensor' and any(x in a.levels for x in ('L2','L3')) else None
        if a.job=='sensor':
            frames=[]
            for i in range(20,37):
                r=render(sensor,d,i,s.preset(i))
                frames.append(dict(raw=i,**describe(r)))
                print(i,frames[-1]['px'],flush=True)
            assert all(r['px']['a17'][1]>0 for r in frames)
            write(d/'clip.json',frames)
        else:
            done={}
            for mode in (['coast','brake'] if not driver else ['model']):
                for name in a.levels.split(','):
                    label=name if driver else name+'_'+mode
                    done[label]=rollout(s,(sensor,driver,smart),d,label,a.end,a.seed,mode,all_views=a.all_views)
            if a.counter and driver:
                horizon=len(done['base'])-1
                rollout(s,(sensor,driver,smart),d,'L1_replay',horizon,a.seed,play=done['base'],all_views=a.all_views)
                if 'L2' in done:
                    rollout(s,(sensor,driver,smart),d,'L2_blind',horizon,a.seed,ego_history=done['base'],all_views=a.all_views)
            if driver and a.late and a.end>30:
                rollout(s,(sensor,driver,smart),d,'L3_late',a.end,a.seed,delay=30,all_views=a.all_views)
            if driver and a.log_context:
                rollout(s,(sensor,driver,smart),d,'L2_log',a.end,a.seed,ego_history=[{'actors':r} for r in s.log],all_views=a.all_views)
        write(d/'success.json',dict(seconds=time.time()-start))
    finally:
        for worker in reversed(jobs):worker.close()
if __name__=='__main__':main()
