"""No GPU or renderer. Check CPU policy, packet identity, controller, and recorded front ReCam dispatch."""
import hashlib,os,tempfile,subprocess,sys,json
from types import SimpleNamespace
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
from loop import D,J,run,phase,export,audit
from world import read,write,h,Scene,advance
ORIGIN=J/'work/diff115/L1'
def packet(scene,i):
    row=read(ORIGIN/'states'/('%03d.json'%i))
    proof=read(ORIGIN/f'raw{i:03}'/'sensor.json')
    return run.sense(scene,i,proof,row['actors']['ego'],row['speed'],row['rate'])

def gate_test(scene):
    from serve_sparse import preprocess,plan_delta
    q=packet(scene,0)
    bad=[{**q,'actors':{}},{**q,'views':{**q['views'],'front':{**q['views']['front'],'owner_px':{}}}},
         {**q,'raw':5}]
    rejected=0
    for item in bad:
        try:preprocess(item,None,None)
        except ValueError:rejected+=1
    assert rejected==len(bad)
    assert np.array_equal(plan_delta(np.zeros((6,2))),np.zeros((6,2)))
    return rejected

def dispatch(scene):
    q=packet(scene,75)
    actual=read(ORIGIN/'raw075'/'diffusion.json')
    class Archived:
        def call(self,req):
            assert [int(Path(p).parent.name[3:]) for p in req['frames']]==list(range(59,76))
            assert req['grid']=='hold121' and req['steps']==12
            return actual
    def check(q):
        return dict(path=q['views']['front']['path'])
    obj=phase.Policy.__new__(phase.Policy)
    obj.agent=SimpleNamespace(call=check)
    obj.gen=Archived()
    obj.a=SimpleNamespace(diffuse=True,start=60,grid='hold121')
    # Route archived proof to a temporary output to prevent any modification of the original.
    with tempfile.TemporaryDirectory(dir=D) as name:
        td=Path(name)
        for i in range(59,76):
            folder=td/f'raw{i:03}';folder.mkdir()
            os.link(ORIGIN/folder.name/'front.png',folder/'front.png')
        os.link(ORIGIN/'raw075'/'recam.png',folder/'recam.png')
        q['views']['front']['path']=str(folder/'front.png')
        result=obj.call(q)
        assert result['path']==str(folder/'recam.png') and result['diffused_front']==actual['sha256']
    return actual['sha256']

def main():
    scene=Scene()
    packets=[dict(op='reset',token='cpu_test')]+[packet(scene,i) for i in (0,5)]
    if '--existing' in sys.argv:
        assert [json.loads(s) for s in (D/'probe.jsonl').read_text().splitlines()]==packets
        data=(D/'probe.jsonout').read_text()
    else:
        data=subprocess.run(['bash',str(D/'serve.sh'),'cpu'],input=''.join(json.dumps(x)+'\n' for x in packets),
                            text=True,stdout=subprocess.PIPE,check=True).stdout
    replies=[json.loads(x) for x in data.splitlines()]
    assert len(replies)==3 and replies[0]['device']=='cpu'
    reference=read(D.parent/'sparsedrive/cpu_actual.json')['steps']
    details=[]
    for x,y in zip(replies[1:],reference):
        assert x['tracks']==y['tracks'] and x['bgr_sha256']==y['bgr_sha256'] and x['plan_streetworld']==y['plan']
        details.append(dict(raw=x['raw'],history=x['pose_check']['history'],pose_error=x['pose_check']['max_error'],
                            bgr=x['bgr_sha256'],equal_boxes=len(x['tracks']),first_plan=x['plan'][0]))
    class Sensor:
        resume=None
        def call(self,q):
            target=Path(q['out'])
            folder=ORIGIN/target.name
            proof=read(folder/'sensor.json')
            assert proof['actors']==q['actors']
            target.mkdir()
            for cam in run.CAMS:
                p=target/(cam+'.png')
                os.link(folder/p.name,p)
                proof['views'][cam]['path']=str(p)
            write(target/'sensor.json',proof)
            return dict(proof,seconds=0.,receipt_sha256=h((target/'sensor.json').read_bytes()))
    class Driver:
        pose=True
        def call(self,q):
            idx=0 if q['op']=='reset' else q['raw']//5+1
            if idx:
                for name,item in q['views'].items():
                    assert h(Path(item['path']).read_bytes())==replies[idx]['camera_sha256'][name]
                assert q['T_map_ego']==packets[idx]['T_map_ego']
            return replies[idx]
    with tempfile.TemporaryDirectory(dir=D) as td:
        run.write=export
        try:run.rollout(scene,(Sensor(),Driver(),None),Path(td),'L1',10,all_views=True)
        finally:run.write=write
        interface=audit(Path(td)/'L1',scene,SimpleNamespace(end=10,diffuse=False,start=60))
    # Separate numerical check of a zero-acceleration, constant-speed target at the rear axle.
    tracker=run.Tracker()
    pose=scene.log[10]['ego']
    v=5.
    tracker.set_plan([[0.,v*.5*i] for i in range(1,7)],pose,v)
    control=tracker.command(pose,v,0.,.1)
    nxt,speed,_=advance(pose,v,control['accel'],control['steer'],.1)
    assert abs(control['accel'])<1e-8 and abs(speed-v)<1e-8 and abs(np.linalg.norm(np.subtract(nxt[:2],pose[:2]))-.5)<1e-7
    report=dict(device='cpu',live_gpu_runs=0,policy_checks=details,archived_interface=interface,
                rejected_extra_or_stale=gate_test(scene),road_dispatch_archived_sha=dispatch(scene),
                constant_speed_control=control,offset_removed_m=[0.,.9437130093574524],
                code={p.name:h(p.read_bytes()) for p in D.iterdir() if p.suffix in ('.py','.sh')})
    (D/'cpu_check.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False))
if __name__=='__main__':
    sys.path.insert(0,str(D.parent/'sparsedrive'))
    main()
