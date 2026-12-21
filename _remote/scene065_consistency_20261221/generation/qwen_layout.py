"""Single Conv3d memory-layout trial. Never changes BF16, arithmetic ops, or cuDNN flags."""
import argparse,fcntl,multiprocessing as mp,time,traceback
import qwen_resident as r
import qwen_formal as f
from qwen_full import require,sha,read,save,digest,MODEL,OUT,D

MODE='channels_last_3d_on_patch_proj_only'

def timed_layout(torch,call,x,w,b):
    # Accelerate places the tensors first. Neither the module nor its parameters are modified.
    a=x.contiguous(memory_format=torch.channels_last_3d)
    weight=w.contiguous(memory_format=torch.channels_last_3d)
    return call(a,weight,b).contiguous()

def compare_layout(torch,call,x,w,b):
    def measure(fn):
        first=torch.cuda.Event(enable_timing=True)
        last=torch.cuda.Event(enable_timing=True)
        first.record()
        y=fn()
        last.record()
        last.synchronize()
        u=y.contiguous().view(torch.uint8)
        require(torch.isfinite(y).all(),'Nonfinite patch projection')
        return u,dict(seconds=first.elapsed_time(last)/1000.,digest=digest(u.cpu().numpy().tobytes()))
    a,original=measure(lambda:call(x,w,b))
    c,trial=measure(lambda:timed_layout(torch,call,x,w,b))
    equal=torch.equal(a,c)
    return dict(equal=equal,bytes=a.numel(),original=original,trial=trial,
                useful=equal and trial['seconds']<.85*original['seconds'],
                shape=list(x.shape),strides=list(x.stride()),weight=list(w.shape),
                dtype=str(x.dtype),cudnn=torch.backends.cudnn.version(),
                deterministic=torch.backends.cudnn.deterministic,benchmark=torch.backends.cudnn.benchmark)

class Layout(r.Resident):
    def __init__(self,*args):
        super().__init__(*args)
        self.comparisons=[]
        self.testing=False
        self.recheck=True
        conv=self.pipe.text_encoder.model.visual.patch_embed.proj
        orig=conv._conv_forward
        torch=self.torch
        def project(x,w,b):
            require(x.ndim==5 and w.ndim==5 and x.dtype==w.dtype==torch.bfloat16,'Conv3d binding')
            if self.testing or self.recheck:
                # The original call inside the event timer is nn.Conv3d._conv_forward.
                ref=lambda *a:torch.nn.Conv3d._conv_forward(conv,*a)
                start=torch.cuda.Event(enable_timing=True)
                end=torch.cuda.Event(enable_timing=True)
                start.record()
                test=compare_layout(torch,ref,x,w,b)
                end.record()
                end.synchronize()
                test['check_cuda_s']=start.elapsed_time(end)/1000.
                print('PATCH_CHECK',test,flush=True)
                self.comparisons.append(test)
                self.recheck=False
                if not self.testing:
                    require(test['equal'],'Cold process layout changed projection')
                elif not test['useful']:
                    raise NoBenefit
            return timed_layout(torch,orig,x,w,b)
        conv._conv_forward=project
    def call(self,*a,**kw):
        n=len(self.comparisons)
        entry=super().call(*a,**kw)
        entry['mode']=MODE
        entry['projection_checks']=self.comparisons[n:]
        exclude=sum(x['check_cuda_s'] for x in entry['projection_checks'])
        entry['separate_probe_cuda_s']=exclude
        if exclude:
            entry['cuda_seconds_by_module']['text'][0]-=exclude
            entry['text_excluding_patch_cuda_s']-=exclude
            entry['cuda_s']=sum(map(sum,entry['cuda_seconds_by_module'].values()))
        return entry

class NoBenefit(Exception):pass

def probe(root,identity):
    folder=root/'attempts'/str(time.time_ns())
    data=r.plan('four')
    result=dict(identity=identity,passed=False,checked=[],optimizer_updates=0,attempt=str(folder))
    save(folder/'started.json',identity)
    try:
        engine=Layout(MODEL,data['versions'],data['timesteps'])
        engine.testing=True
        result['projection']=engine.comparisons
        for base,src in zip(r.references(),data['rows'][:3],strict=True):
            entry=engine.call(src,folder/src['camera'],identity)
            same=r.compare(base,entry)
            result['checked'].append(dict(output=entry,comparison=same))
            print('LAYOUT_IMAGE',same,flush=True)
            if not same['equal']:raise NoBenefit
        require(len(engine.comparisons)==3 and all(x['useful'] for x in engine.comparisons),'Missing timing')
        result['passed']=True
    except NoBenefit:
        result['reason']='unequal projection, inadequate gain or changed image'
    except Exception as exc:
        traceback.print_exc()
        result['reason']=repr(exc)
    save(root/'gate.json',result)

def check_gate(gate,identity):
    require(gate['identity']==identity,'Layout identity')
    if not gate['passed']:return False
    require(len(gate['checked'])==len(gate['projection'])==3,'Image count')
    for orig,entry,test in zip(r.references(),gate['checked'],gate['projection'],strict=True):
        require(test['equal'] and test['useful'] and test['original']['digest']==test['trial']['digest'],'Projection')
        check=r.compare(orig,entry['output'])
        require(check==entry['comparison'] and check['equal'],'Image changed')
    return True

def starter(identity,device):
    f.Inference=Layout
    f.first_process(identity,device,MODEL)

def run(args):
    require(args.stage=='all' and args.run_gpu_for_input_sha256==f.PIN,'Pin full 597 inputs')
    f.audit()
    approval=f.reviews()
    with (D/'gpu.lock').open('a') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        device=f.hardware()
        f.check_model(MODEL)
        prior=r.control(device)[1]/'gate.json'
        require(r.validate(read(prior),device),'Missing resident proof')
        ident=dict(device=device,version=f.version(approval),prior=sha(prior),script=sha(__file__),mode=MODE)
        root=OUT/'layout'/f.key(ident)
        receipt=root/'gate.json'
        if not receipt.exists():
            p=mp.get_context('spawn').Process(target=probe,args=(root,ident))
            p.start()
            p.join()
            require(p.exitcode==0,'Layout check process exited unexpectedly')
        if not check_gate(read(receipt),ident):
            print('NATIVE_RESIDENT_FALLBACK',receipt,flush=True)
            args.model_dir=MODEL
            return r.run_formal(args,device,read(prior))
        print('LAYOUT_VERIFIED',receipt,flush=True)
        identity=f.version(approval)
        identity.update(mode=MODE,resident=sha(r.__file__),layout=sha(__file__),
                        probe_sha256=sha(prior),layout_sha256=sha(receipt))
        f.Inference=Layout
        session=f.Session(identity,device,MODEL)
        save(session.root/'version.json',identity)
        print('VERSION',session.root,session.eng,flush=True)
        if f.FINAL.exists():
            require(sha(f.FINAL)==sha(session.root/'manifest.json'),'Different final manifest')
            for i,src in enumerate(session.data['rows']):
                session.frame('formal',i,src,existing=True)
            return
        if not (session.eng/'initial/00000/complete.json').exists():
            p=mp.get_context('spawn').Process(target=starter,args=(identity,device))
            p.start()
            p.join()
            require(p.exitcode==0,'Engineering startup failed')
        gate=session.engineering(False)
        print('SMOKE VERIFIED',session.smoke,gate['cuda_s'],flush=True)
        session.formal(gate)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['all'])
    parser.add_argument('--run-gpu-for-input-sha256',required=True)
    run(parser.parse_args())

