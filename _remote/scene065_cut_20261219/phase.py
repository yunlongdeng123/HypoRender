"""Single-factor online ablations. Key-frame observations are bound to the simulated state."""
import run
from run import *

class ReplayIfExact:
    resume=None
    def __init__(self,d,clean):
        self.d=d;self.clean=clean;self.worker=None
        self.parent='clean115' if clean else 'native115'
    def call(self,req):
        target=Path(req['out'])
        item=ROOT/'work'/self.parent/target.parent.name/target.name
        old=item/'sensor.json'
        p=read(old) if old.exists() else {}
        if p.get('actors')==req['actors'] and p.get('raw')==req['raw'] and p['checkpoint']==MODEL:
            assert ('road_atlas' in p)==self.clean and not p['diffusion']
            target.mkdir()
            for k in CAMS:
                path=target/(k+'.png')
                os.link(item/path.name,path)
                p['views'][k]['path']=str(path)
            p.update(reused_from=str(item),parent_sha256=h(old.read_bytes()))
            write(target/'sensor.json',p)
            return dict(p,seconds=0.,receipt_sha256=h((target/'sensor.json').read_bytes()))
        if self.worker is None:
            self.worker=Service('sensor',self.d,'compact.sh' if self.clean else 'launch.sh')
        return self.worker.call(req)
    def close(self):
        if self.worker:self.worker.close()

class Policy:
    pose=True
    def __init__(self,d,a):
        self.d=d;self.a=a;self.gen=None
        self.agent=Service('uniad',d,'launch_gate.sh' if a.gate else 'launch_pose101.sh')
    def call(self,q):
        if q['op']=='reset':return self.agent.call(q)
        t=q['raw']
        if not self.a.diffuse or t<self.a.start:
            return self.agent.call(q)
        folder=Path(q['views']['front']['path']).parent
        frames=[str(folder.parent/f'raw{i:03}'/'front.png') for i in range(t-16,t+1)]
        assert frames[-1]==q['views']['front']['path']
        path=folder/'recam.png'
        req=dict(frames=frames,raw=t,steps=12,grid=self.a.grid,out=str(path))
        if self.gen is None:self.gen=Service('recam',self.d)
        proof=self.gen.call(req)
        assert proof['inputs']==list(range(t-16,t+1)) and proof['sha256']==h(path.read_bytes())
        assert proof['input_sha256']==[h(Path(x).read_bytes()) for x in frames]
        assert proof['grid']==self.a.grid and proof['diffusion'] and proof['raw']==t and proof['correlation']>.70
        write(folder/'diffusion.json',proof)
        q['views']['front']['path']=str(path)
        ret=self.agent.call(q)
        ret['diffused_front']=proof['sha256']
        print('causal',t,round(proof['seconds'],2),round(proof['correlation'],4),flush=True)
        return ret
    def close(self):
        self.agent.close()
        if self.gen:self.gen.close()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('name');p.add_argument('--levels',default='L1')
    p.add_argument('--end',type=int,default=115);p.add_argument('--start',type=int,default=60)
    p.add_argument('--grid',choices=['hold61','hold121'],default='hold121')
    p.add_argument('--gate',action='store_true');p.add_argument('--diffuse',action='store_true')
    a=p.parse_args()
    assert a.gate!=a.diffuse and a.start>=20 and a.start%5==0
    d=ROOT/'work'/a.name;d.mkdir()
    codes={str(p.relative_to(ROOT)):h(p.read_bytes()) for p in [ROOT/x for x in
         ['phase.py','world.py','run.py','recam/serve.py','sensor/service.py','sensor/road.py','sensor/clean.py','uniad/serve.py','uniad/pose101.py','uniad/track_gate.py']]}
    write(d/'settings.json',dict(args=dict(**vars(a),pose=True,v101=True,all_views=True,clean=a.diffuse),codes=codes))
    t=time.time();s=Scene()
    sensor=ReplayIfExact(d,a.diffuse);driver=Policy(d,a)
    try:
        for k in a.levels.split(','):
            assert k in ('L1','base')
            rows=rollout(s,(sensor,driver,None),d,k,a.end,all_views=True)
            if a.diffuse:
                ref=read(ROOT/'work'/sensor.parent/k/'rollout.json')['states']
                for i in range(a.start+1):
                    assert rows[i]['state']==ref[i]['state']
                    if 'plan' in rows[i] and i<a.start:assert rows[i]['plan']==ref[i]['plan']
                assert read(d/k/'rollout.json')['recam_raw']==list(range(a.start,len(rows)-1,5))
        write(d/'success.json',dict(seconds=time.time()-t))
    finally:
        driver.close();sensor.close()
if __name__=='__main__':main()
