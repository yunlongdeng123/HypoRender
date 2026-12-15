"""Run R04 source/condition comparisons after existing jobs. No power operations."""
import argparse,os,shutil,subprocess,sys,time,traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from full_recam import HERE,MODEL,CAM,LEASE,CASES,directory,base,q,sha,read,require,save,runtime

def instance():
    return dict(container=Path("/proc/1/stat").read_text().split()[21],hardware=q.device())
def worker(pid):
    p=Path("/proc")/str(pid)/"stat"
    try:
        s=p.read_text().split()
        return None if s[2]=="Z" else s[21]
    except FileNotFoundError:
        return None

class Series:
    def __init__(self,args):
        self.log=HERE/"logs"/args.job
        self.log.mkdir(exist_ok=False)
        self.ident=instance()
        self.args=args
        self.ledger=[]
        self.errors={}
        self.reviews={}
        self.blockers={p:worker(p) for p in args.after}
        self.waiting=set(args.cases)
        save(self.log/"protocol.json",dict(code=sha(__file__),pid=os.getpid(),checkpoint=MODEL,
              cases=args.cases,device=self.ident,wait_for=self.blockers,prepared_from=args.prepared_from,training=0,keep_on=True,
              windows=[0,78],seed=0,steps=50,qwen_steps=8,cameras=list(CAM),input_resolution=[832,480]))
    def state(self,status,**kw):
        item=dict(status=status,updated=time.time(),controller=os.getpid(),remaining=sorted(self.waiting),
                 cases=self.args.cases,stages=len(self.ledger),errors=self.errors,reviews=self.reviews,keep_on=True,**kw)
        save(self.log/"status.json",item)
        print(time.strftime("%F %T"),status,kw,flush=True)
    def run(self,case,label,python,script,*args,gpu=False):
        start=time.time()
        for attempt in range(3):
            file=self.log/(case+"_"+label+"_"+str(time.time_ns())+".log")
            inputs=[str(a) for a in args]
            self.state("executing",case=case,stage=label,gpu=gpu,attempt=attempt,log=str(file))
            scriptfile=HERE/script
            try:
                require(shutil.disk_usage(HERE).free>2*2**30,"Insufficient space")
                env=q.env(python)
                if gpu:
                    require(runtime()==self.ident,"Changed GPU")
                else:env["CUDA_VISIBLE_DEVICES"]=""
                digest=sha(scriptfile)
                with file.open("xb") as out:
                    ret=subprocess.run([str(python),"-Bu",script,*inputs],cwd=HERE,stdout=out,stderr=subprocess.STDOUT,
                        env=env,pass_fds=(self.lease.fileno(),) if gpu else (),check=True)
                require(sha(scriptfile)==digest,"Script changed during job")
                self.ledger.append(dict(case=case,label=label,attempt=attempt,script=script,sha256=digest,
                    gpu=gpu,elapsed=time.time()-start,log=str(file),log_sha256=sha(file)))
                save(self.log/"steps.json",self.ledger)
                return
            except Exception as exc:
                print(repr(exc),flush=True)
                if attempt==2:raise
                time.sleep(30*(1+attempt))

    def prepare(self,case):
        root=directory(case)
        done=read(root/"complete.json")
        require(done["checkpoint"]==MODEL and done["verified"] and done["images"]==597,"Rig incomplete")
        if self.args.prepared_from:
            src=HERE/"logs"/self.args.prepared_from
            plan=read(src/"protocol.json")
            prior=read(src/(case+"_prepared.json"))
            require(plan["checkpoint"]==MODEL and plan["device"]==self.ident and prior["verified"] and
                    sha(root/"complete.json")==prior["native"] and all(
                     sha(base(case,k)/"conditions.json")==prior["conditions"][k] for k in CAM),"Preparation changed")
            steps=[r for r in read(src/"steps.json") if r["case"]==case and not r["gpu"]]
            require([r["label"] for r in steps]==["condition_"+k for k in CAM]+["prepare_"+k for k in ("four","clip","full")]
                    and all(r["sha256"]==sha(HERE/r["script"]) and r["log_sha256"]==sha(r["log"]) for r in steps),
                    "Missing or changed CPU preparation")
            self.ledger.extend(steps)
            save(self.log/"steps.json",self.ledger)
            save(self.log/(case+"_prepared.json"),dict(prior,previous=sha(src/(case+"_prepared.json"))))
            return
        for cam in CAM:
            self.run(case,"condition_"+cam,q.RECAM,"full_recam.py",case,"prepare",cam)
        for stage in ("four","clip","full"):
            self.run(case,"prepare_"+stage,q.S1,"full_turbo.py","prepare",stage,"--case",case)
        save(self.log/(case+"_prepared.json"),dict(native=sha(root/"complete.json"),
             conditions={cam:sha(base(case,cam)/"conditions.json") for cam in CAM},verified=True))
    def execute(self,case):
        root=directory(case)
        fd=self.lease.fileno()
        frozen={f:sha(HERE/f) for f in ("full_recam.py","full_turbo.py","full_turbo_smoke.py","lateral_sample.py")}
        save(self.log/(case+"_drivers.json"),frozen)
        def check():
            require(all(sha(HERE/f)==v for f,v in frozen.items()),"Changed generator")
        for stage in ("four","replay","clip","full"):
            check()
            self.run(case,"turbo_"+stage,q.S1,"full_turbo_smoke.py" if stage=="replay" else "full_turbo.py",
                     "run",stage,"--case",case,"--lease-fd",fd,gpu=True)
            proof=read(root/"turbo"/(stage+".json"))
            require(proof["verified"] and proof["case"]==case and proof["checkpoint"]==MODEL
                     and proof["steps"]==8 and set(proof["cameras"])==set(CAM),"Turbo release")
            if stage=="replay":
                require(proof["matched_rgb"]==3 and proof["real_cuda_s"]>=600,"No real smoke")
        for cam in CAM:
            check()
            self.run(case,"recam_"+cam,q.RECAM,"full_recam.py",case,"sample",cam,fd,gpu=True)
            stream=read(base(case,cam)/"stream.json")
            require(stream["verified"] and stream["frames"]==199 and stream["formal_steps"]==100,"Camera incomplete")
    def review(self,case):
        root=directory(case)/"tri"
        for attempt in range(3):
            log=self.log/f"{case}_review_{attempt}.log"
            with log.open("xb") as f:
                done=subprocess.run([q.S1,"-Bu","full_audit.py",case],cwd=HERE,stdout=f,
                    stderr=subprocess.STDOUT,env=dict(q.env(q.S1),CUDA_VISIBLE_DEVICES=""))
            if not done.returncode:break
            if attempt==2:raise RuntimeError("Review failed "+str(log))
            time.sleep(20)
        data=read(root/"readback.json")
        ver=data["version"]
        require(ver in ("raw","align04") and data["frames"]==199 and data["case"]==case,"Readback")
        audit=root/"audit.json" if ver=="raw" else root/ver/"audit.json"
        result=read(audit)
        require(sha(audit)==data["audit_sha256"] and result["verified"] and result["case"]==case and
            result["accepted"]==(not data["review_only"]) and
            result["accepted"]==(result["sync_pass"] and result["cross_view_pass"]),"Mismatched review")
        out=dict(audit_sha256=sha(audit),version=ver,raw_sha256=sha(root/"audit.json"),
                 engineering=result["accepted"],readback=sha(root/"readback.json"),
                 human_review=None,checkpoint=MODEL,log_sha256=sha(log))
        save(self.log/(case+"_summary.json"),out)
        return out
    def main(self):
        with ThreadPoolExecutor(max_workers=1) as pool:return self.process(pool)
    def process(self,pool):
        prepared=set()
        reviews={}
        start=time.monotonic()
        while self.waiting:
            for case in self.args.cases:
                if case not in self.waiting or case in prepared:continue
                if not (directory(case)/"complete.json").exists():continue
                try:
                    self.prepare(case)
                    prepared.add(case)
                except Exception as e:
                    self.errors[case]="preparation "+repr(e)
                    self.waiting.remove(case)
                    traceback.print_exc()
            live=[p for p,t in self.blockers.items() if t and worker(p)==t]
            if not self.waiting:break
            if live:
                self.state("waiting_for_earlier_jobs",pids=live,prepared=sorted(prepared))
                time.sleep(30)
                continue
            choices=[c for c in self.args.cases if c in self.waiting and c in prepared]
            if not choices:
                if time.monotonic()-start>120*60:break
                self.state("waiting_for_native")
                time.sleep(20)
                continue
            with LEASE.open("rb") as self.lease:
                try:
                    q.lock(self.lease)
                    device=runtime()
                except (RuntimeError,ValueError) as e:
                    self.state("waiting_for_gpu",reason=str(e))
                    time.sleep(20)
                    continue
                require(device==self.ident,"GPU mismatch")
                case=choices[0]
                try:
                    self.execute(case)
                    reviews[case]=pool.submit(self.review,case)
                except Exception as e:
                    self.errors[case]=repr(e)
                    traceback.print_exc()
                self.waiting.remove(case)
        for case,review in reviews.items():
            self.state("auditing",case=case)
            try:self.reviews[case]=review.result()
            except Exception as e:
                self.errors[case]=repr(e)
                traceback.print_exc()
        ok=not self.errors and not self.waiting
        accepted=all(r["engineering"] for r in self.reviews.values())
        self.state(("finished" if accepted else "review_only") if ok else "incomplete")
        return 0 if ok else 1

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("job")
    ap.add_argument("cases",choices=CASES,nargs="+")
    ap.add_argument("--after",type=int,nargs="*",default=[])
    ap.add_argument("--prepared-from",type=str)
    args=ap.parse_args()
    require(args.job.isidentifier() and (not args.prepared_from or args.prepared_from.isidentifier())
            and len(set(args.cases))==len(args.cases),"Bad series")
    raise SystemExit(Series(args).main())
