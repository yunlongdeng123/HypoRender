"""No CUDA, render or training. Execute the exact native clone selector with CPU fixture tensors."""
from cpu_data import *
import clone_guard as cg
import tempfile
import torch
def fixture_methods(path):
    src=ast.parse(path.read_text())
    m,=[p for p in src.body if isinstance(p,ast.ClassDef) and p.name=='GaussianModel']
    methods={n.name:n for n in m.body if isinstance(n,ast.FunctionDef)}
    f=methods['densify_and_clone']
    routing=methods['densify_and_prune']
    # Stop the CPU-only routing test immediately after clone and split invocation.
    # The actual native CUDA optimizer and removal code is never executed here.
    assert isinstance(routing.body[0],ast.If) and ast.unparse(routing.body[0].test)=='not prune_only'
    routing.body=routing.body[:1]
    ns={'torch':torch}
    exec(compile(ast.Module([f,routing],[]),str(path),'exec'),ns)
    return ns[f.name],ns[routing.name]
native,route=fixture_methods(R0/'engine/scene/gaussian_model.py')
class Fixture:
    t_grad=False;no_time_split=True;surgery=None;contract=True;percent_dense=.01
    bank=SimpleNamespace(scale=float(np.linalg.norm(T[:3,0])))
    T=1.;densify_and_clone=native;densify_and_prune=route
    def __init__(self,path):
        with np.load(path) as z:
            self.research_uid=torch.from_numpy(z['uid'])
            self.research_next_uid=int(z['next_uid'])
            self._sgcm_lineage_ids=torch.from_numpy(z['lineage'])
            self._xyz=torch.from_numpy(z['xyz'])
    @property
    def get_xyz(self):return self._xyz
    @property
    def get_scaling(self):return self._scaling.exp()
    @property
    def get_scaling_t(self):return self._scaling_t.exp()
    def densification_postfix(self,*values,**kw):
        i=kw['sgcm_parent_indices']
        self.parents=self.research_uid[i].tolist()
        assert torch.equal(values[0],self.get_xyz[i]) and torch.equal(values[4],self._scaling[i])
    def densify_and_split(self,grads,grad_threshold,extent,grads_t,threshold,time_split):
        assert not time_split
        self.split_grad=grads.clone()
        self.split_grad_t=grads_t.clone()
        self.split_uid=self.research_uid[(self.get_scaling.max(1).values>.01)&(grads[:,0]>=grad_threshold)].tolist()
    def set_rows(self,u,l,x,step):
        n=len(u)
        self.research_uid=u.clone();self._sgcm_lineage_ids=l.clone()
        self._xyz=x.clone();self.abc_step=step
        self._scaling=torch.full((n,3),-6.)
        self._scaling[::7]=-3.
        self._features_rest=torch.zeros(n,3);self._features_dc=torch.ones(n,3)
        self._opacity=torch.full((n,1),-4.);self._t=torch.zeros(n,1)
        self._rotation=torch.zeros(n,4);self._rotation[:,0]=1.
        self._scaling_t=torch.zeros(n,1);self._velocity=torch.zeros(n,3)
        self.xyz_gradient_accum=torch.full((n,1),.0003);self.xyz_gradient_accum[::13]=.00001
        self.t_gradient_accum=torch.zeros(n,1);self.denom=torch.ones(n,1)
    def check(self):
        orig={k:(i.clone(),id(i)) for k,i in vars(self).items() if torch.is_tensor(i) and not k.startswith('split_')}
        self.densify_and_prune(.00017,.005,1.,5,.002)
        for k,(v,i) in orig.items():assert torch.equal(getattr(self,k),v) and id(getattr(self,k))==i,k
        return self.parents,self.split_uid,self.split_grad,self.split_grad_t

def main():
    assert not torch.cuda.is_initialized() and torch.get_num_threads()==1
    sample=N/'D02.npz'
    mask=G/'D02/mask.npz'
    manifest=read(mask.parent/'manifest.json')
    assert manifest['mask_sha']==sha(mask) and manifest['status']=='FIXED_UIDS_2K'
    with np.load(mask) as z:
        watch=set(z['uid'].tolist());ancestry=set(z['lineage'].tolist())
    assert len(watch)==326 and len(ancestry)==103
    baseline,off,on=[Fixture(sample) for _ in range(3)]
    failures=[]
    def fail(name,f):
        try:f()
        except (AssertionError,RuntimeError):failures.append(name)
        else:raise RuntimeError('guard failed: '+name)
    summary=[]
    with tempfile.TemporaryDirectory(dir=G) as temp:
        root=Path(temp)
        def install(m,name,flag):
            out=root/name;out.mkdir()
            return cg.install(m,anchor=OLD,mask=mask,output=out,enabled=flag)
        on_handle=install(on,'on',True)
        off_handle=install(off,'off',False)
        # A real D05 UID set tests membership and provenance after a restart.
        # This checks index wiring only; the archived state was trained without the gate.
        resume=OLD.parent.parent/'formal_SH/complete_005000.pt'
        later=Fixture(N/'D05.npz')
        dst=root/'late'
        dst.mkdir()
        late_handle=cg.install(later,anchor=resume,prefix=OLD,mask=mask,output=dst,enabled=True)
        later.abc_step=5100
        candidate=torch.ones_like(later.research_uid,dtype=torch.bool)
        filtered=late_handle.screen(later,candidate,False)
        remaining=set(later.research_uid.tolist())&watch
        assert set(later.research_uid[~filtered].tolist())==remaining and candidate.all()
        assert len(remaining)<len(watch)
        late=late_handle.finish()
        assert late['blocked']==len(remaining)
        del later,late_handle,candidate,filtered
        fail('double_install',lambda:install(on,'again',True))
        fail('non_boolean',lambda:install(baseline,'unsafe',1))
        stale=Fixture(sample);stale._xyz[0,0]+=.01
        fail('foreign_state',lambda:install(stale,'stale',True))
        del stale
        wrong=Fixture(sample);wrong._sgcm_lineage_ids[0]+=1
        fail('wrong_lineage',lambda:install(wrong,'wrong',True))
        del wrong
        # Force the two native selection branches and ordinary siblings with
        # the same lineage. New UIDs must never inherit a block.
        u0=baseline.research_uid;l0=baseline._sgcm_lineage_ids;x0=baseline.get_xyz
        siblings=np.flatnonzero(np.isin(l0.numpy(),list(ancestry))&~np.isin(u0.numpy(),list(watch)))
        tracked=np.flatnonzero(np.isin(u0.numpy(),list(watch)))
        assert len(siblings)>200
        first=np.sort(np.r_[tracked,siblings[:200]])
        u=u0[first];l=l0[first];x=x0[first]
        new_u=torch.arange(baseline.research_next_uid,baseline.research_next_uid+len(tracked))
        k=np.arange(0,len(u),3)[::-1].copy()
        variants=[(u,l,x),(torch.cat([u[k],new_u]),torch.cat([l[k],l0[tracked]]),torch.cat([x[k],x0[tracked]])),
                  (new_u,l0[tracked],x0[tracked])]
        for step,(u,l,x) in zip([2100,2200,2300],variants):
            for model in (baseline,off,on):model.set_rows(u,l,x,step)
            r0,r1,r2=[model.check() for model in (baseline,off,on)]
            chosen,off_choice,on_choice=[set(a[0]) for a in (r0,r1,r2)]
            assert off_choice==chosen and on_choice==(chosen-watch)
            assert r1[0]==r0[0] and r2[0]==[k for k in r0[0] if k not in watch]
            assert r0[1]==r1[1]==r2[1]
            for p in (2,3):assert torch.equal(r0[p],r1[p]) and torch.equal(r1[p],r2[p])
            assert step==2300 or (set(r0[1])&watch)
            assert step==2300 or (chosen&watch)
            assert bool(on_choice)
            summary.append(dict(step=step,rows=len(u),would_clone=len(chosen),enabled_clones=len(on_choice),
                split_candidates=len(r2[1]),tracked_split_candidates=len(set(r2[1])&watch),vetoed=len(chosen&watch)))
        fail('duplicate_step',on.check)
        audit,reference=on_handle.finish(),off_handle.finish()
        assert reference['blocked']==0 and reference['eligible_events']==audit['blocked']>0
        assert summary[-1]['vetoed']==0 and summary[0]['vetoed']>0
        fail('finished_session',on.check)
    assert not torch.cuda.is_initialized()
    # Corrected runtime uses the byte-identical method. Verify compilation from
    # that source independently as well.
    f,_=fixture_methods(R1/'engine/scene/gaussian_model.py')
    native2=types.MethodType(f,baseline)
    cg._local_method(native2,R1,lambda model,flag,t:flag)
    result=dict(status='CPU_CHECKED',scripts={k:sha(HERE/k) for k in ['clone_guard.py','prepare.py','cpu_data.py','guard_test.py']},
        native_sha=cg.NATIVE,old_plan=sha(mask),old_checkpoint=manifest['prefix_sha'],counts=manifest['counts'],
        D05_replayed_uid_intersection=len(remaining),SH_continuation_mask_check=True,actual_gpu_resume_test=False,trigger='ordinary static clone mask only after R 2K, no inheritance',
        tests=summary,negative=failures,artifact='real D02 geometry and 160 raw training sweeps; synthetic CPU gradient fixtures and split observer; no CUDA, rendering, optimizer updates or learned result',cpu_threads=torch.get_num_threads())
    save(G/'cpu_check.json',result)
    save(HERE/'cpu_check.json',result)
    print(result)
if __name__=='__main__':main()
