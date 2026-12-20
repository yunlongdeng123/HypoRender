"""SparseDrive L1 using run.rollout, original ego dynamics and phase.Policy's front ReCam."""
import argparse,sys,time
from pathlib import Path
D=Path(__file__).resolve().parent
J=D.parent.parent
sys.path.insert(0,str(J))
import run,phase
from world import Scene,read,write,h,advance

class Live(phase.Policy):
    def __init__(self,d,a):
        self.d=d;self.a=a;self.gen=None
        (d/'trackerlab').mkdir()
        self.agent=run.Service('trackerlab/live',d,'serve.sh')

def normalize(row):
    row=dict(row)
    if 'uniad' in row:
        item=row.pop('uniad')
        if item['policy']!='SparseDrive-S':raise RuntimeError('unexpected policy')
        row['sparsedrive']=item
    return row

def export(path,obj):
    # run.rollout uses a legacy key in memory. Do not publish these results as UniAD.
    if path.parent.name=='states':
        obj=normalize(obj)
    if path.name=='rollout.json':
        obj=dict(obj,states=[normalize(r) for r in obj['states']],policy='SparseDrive-S',
                 controllers=dict(obj['controllers'],ego='SparseDrive-S'))
    write(path,obj)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--end',type=int,default=115)
    p.add_argument('--levels',choices=['L1','base','base,L1'],default='L1')
    p.add_argument('--clean',action='store_true')
    p.add_argument('--diffuse',action='store_true')
    p.add_argument('--start',type=int,default=60)
    p.add_argument('--grid',choices=['hold61','hold121'],default='hold121')
    a=p.parse_args()
    if not 10<=a.end<=115 or a.start<20 or a.start%5 or a.diffuse and a.start>=a.end:
        p.error('end=10..115; causal ReCam start must be a decision tick >=20 and before end')
    if not a.name or a.name in ('.','..') or Path(a.name).name!=a.name:p.error('one fresh output name')
    if not Path('/dev/nvidia0').exists():p.error('the live scene needs a GPU')
    a.clean=a.clean or a.diffuse
    d=J/'work'/a.name; d.mkdir()
    sources=[D/x for x in ['loop.py','loop.sh','serve.sh','serve_sparse.py']]
    sources+=[J/x for x in ['run.py','world.py','phase.py','recam/serve.py','sensor/service.py',
                            'sensor/compact.py','sensor/clean.py','sensor/road.py','uniad/rear.json',
                            'trackerlab/sparsedrive/model.py','trackerlab/sparsedrive/adapter.py',
                            'trackerlab/sparsedrive/parser_vendor.py']]
    write(d/'settings.json',dict(args=dict(**vars(a),all_views=True,policy='SparseDrive-S',pose=True),
                                 codes={str(x.relative_to(J)):h(x.read_bytes()) for x in sources}))
    scene=Scene()
    start=time.monotonic()
    sensor=run.Service('sensor',d,'compact.sh' if a.clean else 'launch.sh')
    sensor.resume=None;sensor.clean=a.clean
    driver=None
    try:
        driver=Live(d,a)
        run.write=export
        for label in a.levels.split(','):
            run.rollout(scene,(sensor,driver,None),d,label,a.end,all_views=True)
            report=audit(d/label,scene,a)
            write(d/label/'audit.json',report)
            print(report,flush=True)
        write(d/'success.json',dict(seconds=time.monotonic()-start))
    finally:
        run.write=write
        if driver:driver.close()
        sensor.close()

def audit(folder,scene,args):
    import numpy as np
    trace=read(folder/'rollout.json')
    states=trace['states'];last=len(states)-1
    assert last==args.end or states[-1]['hits']
    assert [r['raw'] for r in states]==list(range(last+1))
    assert [r['raw'] for r in states if 'sparsedrive' in r]==list(range(0,last,5))
    repaired=[];peak=0.;max_pose=0.;max_dynamic=0.
    for i,row in enumerate(states):
        assert row==read(folder/'states'/f'{i:03d}.json')
        assert row['actors']['a17']==(scene.cut[i].tolist() if folder.name=='L1' else scene.log[i]['a17'])
        assert row['actors']['a3']==scene.log[i]['a3']
        if 10<=i<last:
            cmd=row['applied']
            pose,v,w=advance(row['actors']['ego'],row['speed'],cmd['accel'],cmd['steer'],scene.t[i+1]-scene.t[i])
            nxt=states[i+1]
            max_dynamic=max(max_dynamic,float(np.abs(np.r_[pose,v,w]-np.r_[nxt['actors']['ego'],nxt['speed'],nxt['rate']]).max()))
        if 'sparsedrive' not in row:continue
        r=row['sparsedrive']
        assert r['pose_check']['history']==(i>0)
        assert np.allclose(row['plan'],np.array(r['plan_streetworld'])-[0.,.9437130093574524],atol=1e-7)
        for cam,hash_ in r['camera_sha256'].items():
            is_recam=cam=='front' and args.diffuse and i>=args.start
            if is_recam:
                repaired.append(i)
                assert r['diffused_front']==hash_
            path=folder/f'raw{i:03d}'/('recam.png' if is_recam else cam+'.png')
            assert h(path.read_bytes())==hash_
        peak=max(peak,r['reserved_MiB'])
        max_pose=max(max_pose,r['pose_check']['max_error'])
    assert repaired==(list(range(args.start,last,5)) if args.diffuse else [])
    assert max_dynamic<1e-8 and max_pose<1e-4
    return dict(label=folder.name,states=len(states),decisions=len(range(0,last,5)),
                collision=trace['collision'],front_recam=repaired,policy_reserved_MiB=peak,
                max_pose_error=max_pose,max_dynamics_error=max_dynamic)
if __name__=='__main__':main()
