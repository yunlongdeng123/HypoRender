"""Two physically closed episodes, linked only until the first changed observation."""
from pathlib import Path
from types import SimpleNamespace
import sys,os,copy,json,time,random
import numpy as np,torch
D=Path(__file__).resolve().parent
T=D.parent;J=T.parent
sys.path[:0]=[str(T/'live'),str(T/'sparsedrive'),str(J)]
import loop,run,phase,serve_sparse
from world import Scene,read,write,h,obj_hash
from fork import digest
def filehash(p):return h(p.read_bytes())
def cfgpaths():
    files=[D/n for n in ['branches.py','fork.py','branches.sh']]+[T/'live'/n for n in ['loop.py','serve_sparse.py']]
    files += [J/n for n in ('run.py','phase.py','world.py','sensor/clean.py','sensor/service.py','sensor/compact.py','sensor/road.py','recam/serve.py','uniad/rear.json','trackerlab/sparsedrive/adapter.py','trackerlab/sparsedrive/parser_vendor.py','trackerlab/sparsedrive/model.py')]
    return {str(f.relative_to(J)):filehash(f) for f in files}
def fingerprint(q):
    return obj_hash(dict(q,views={k:dict(v,path=filehash(Path(v['path']))) for k,v in q['views'].items()}))
class Shared:
    def __init__(self,start):
        self.first=True
        self.start=start
        self.policy=serve_sparse.Online('cuda')
        m=self.policy.model.head
        self.refs=[(m.det_head.instance_bank,'cached_feature cached_anchor metas mask confidence temp_confidence instance_id prev_id'),
             (m.map_head.instance_bank,'cached_feature cached_anchor metas mask confidence temp_confidence instance_id prev_id'),
             (m.motion_plan_head.instance_queue,'metas prev_instance_id prev_confidence period instance_feature_queue anchor_queue prev_ego_status ego_period ego_feature_queue ego_anchor_queue'),
             (self.policy,'prev zero raw time')]
        self.answers={}
    def cache(self):
        return [{k:getattr(b,k) for k in names.split()} for b,names in self.refs]
    @torch.inference_mode()
    def call(self,q):
        if q['op']=='reset':
            ret=self.policy.reset(q['token'])
            if not self.first:
                for (b,_),state in zip(self.refs,copy.deepcopy(self.fixed)):
                    for k,x in state.items():setattr(b,k,x)
                assert digest(self.cache())==self.token
                torch.set_rng_state(self.rng[0]);torch.cuda.set_rng_state(self.rng[1]);np.random.set_state(self.rng[2]);random.setstate(self.rng[3])
            return ret
        i=q['raw']
        if not self.first and i<self.start:
            key,out=self.answers[i]
            assert key==fingerprint(q)
            return copy.deepcopy(out)
        if i==self.start:
            assert digest(self.cache())==self.token
        v=self.policy.step(q)
        if i<self.start:
            self.answers[i]=(fingerprint(q),copy.deepcopy(v))
            if i==self.start-5:
                self.fixed=copy.deepcopy(self.cache());self.token=digest(self.fixed)
                self.rng=(torch.get_rng_state(),torch.cuda.get_rng_state(),np.random.get_state(),random.getstate())
        return v
    def close(self):pass
class Sensor:
    resume=None
    def __init__(self,root,start):
        self.orig=root;self.start=start
        self.driver=run.Service('sensor',root,'compact.sh')
        self.first=True
    def call(self,req):
        if self.first or req['raw']>self.start:return self.driver.call(req)
        out=Path(req['out']);p=self.orig/'L1'/out.name
        meta=read(p/'sensor.json')
        assert req['actors']==meta['actors'] and req['raw']==meta['raw']
        out.mkdir()
        for k,v in meta['views'].items():
            dst=out/(k+'.png')
            assert filehash(p/dst.name)==v['sha256']
            os.link(p/dst.name,dst)
            v['path']=str(dst)
        meta.update(reused_from=str(p),parent_sha256=filehash(p/'sensor.json'))
        write(out/'sensor.json',meta)
        return dict(meta,receipt_sha256=filehash(out/'sensor.json'),seconds=0.)
def main():
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--prefix',default='sd')
    ap.add_argument('--start',type=int,default=60)
    ap.add_argument('--end',type=int,default=115)
    args=ap.parse_args()
    assert __debug__ and args.prefix.isidentifier() and 20<=args.start<args.end<=115 and not args.start%5
    start=args.start
    for k in ('PYTHONPATH','LD_LIBRARY_PATH'):
        if os.environ.get('DRIVER_'+k):os.environ[k]=os.environ['DRIVER_'+k]
        else:os.environ.pop(k,None)
    sc=Scene()
    run.write=loop.export
    a,b=[J/'work'/f'{args.prefix}_{kind}_pair' for kind in ['clean','recam']]
    a.mkdir();b.mkdir()
    first=Sensor(a,start)
    wrapped=None
    try:
        branch=Shared(start)
        for n,d in enumerate([a,b]):
            t=time.monotonic()
            first.first=branch.first=n==0
            conf=SimpleNamespace(name=d.name,clean=True,diffuse=bool(n),start=start,grid='hold121',end=args.end,all_views=True)
            write(d/'settings.json',dict(args=vars(conf),codes=cfgpaths(),policy='SparseDrive-S',prefix_uses_prior=bool(n)))
            wrapped=phase.Policy.__new__(phase.Policy)
            wrapped.a=conf;wrapped.agent=branch;wrapped.gen=None;wrapped.d=d
            rows=run.rollout(sc,(first,wrapped,None),d,'L1',args.end,all_views=True)
            audit=loop.audit(d/'L1',sc,conf)
            print(d.name,audit,flush=True)
            write(d/'L1/audit.json',audit)
            write(d/'success.json',dict(seconds=time.monotonic()-t))
            if n==0:
                if len(rows)<=start+1:
                    print('No decision possible at treatment start',flush=True)
                    return
                ref=rows
            else:
                assert all(x['state']==y['state'] for x,y in zip(ref[:start+1],rows[:start+1]))
                for i in range(0,start,5):
                    assert rows[i]['plan']==ref[i]['plan'] and rows[i]['uniad']==ref[i]['uniad']
                assert rows[start]['uniad']['bgr_sha256']!=ref[start]['uniad']['bgr_sha256']
                write(d/'fork.json',dict(cache=branch.token,shared_decisions=list(range(0,start,5)),common_state_through=start,
                    common_sensor_through=start,arms=[a.name,b.name],rollouts=[filehash(x/'L1/rollout.json') for x in (a,b)]))
            wrapped.close();wrapped=None
    finally:
        first.driver.close()
        if wrapped:wrapped.close()
if __name__=='__main__':main()
