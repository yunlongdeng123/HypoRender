"""Use the CPU-only A3 review interval to advance R04's first nine Qwen images.

The main queue runs its existing full verification again. All operations share
the original exclusive lease. No model can start concurrently on this GPU.
"""
from pathlib import Path
import time,sys,subprocess,os
from full_recam import directory,base,LEASE,read,require,runtime,sha,CAM,q,HERE,save
from full_queue import worker

def main(job,source):
    require(job.isidentifier() and source.isidentifier(),"Job")
    old=HERE/"logs"/source/"status.json"
    ctrl=HERE/"logs"/job
    plan=read(ctrl/"protocol.json")
    pid=plan["pid"]
    token=worker(pid)
    case=plan["cases"][0]
    root=directory(case)
    prepared=read(ctrl/(case+"_prepared.json"))
    require(case=="right10" and token and prepared["native"]==sha(root/"complete.json") and
        all(prepared["conditions"][k]==sha(base(case,k)/"conditions.json") for k in CAM),"Wrong preparation")
    state=ctrl/"overlap.json"
    def emit(stage,**kw):
        save(state,dict(pid=os.getpid(),stage=stage,case=case,at=time.time(),**kw))
        print(time.strftime("%F %T"),stage,kw,flush=True)
    emit("waiting_on_a3")
    while True:
        previous=read(old)
        queue=read(ctrl/"status.json")
        if (worker(pid)!=token or queue["status"]!="waiting_for_earlier_jobs" or
            previous["stage"] in ("failed","verified") or (root/"turbo/four.json").exists()):
            emit("defer_to_main")
            return
        if previous["stage"] in ("audit","post"):break
        time.sleep(10)
    with LEASE.open("rb") as lock:
        try:q.lock(lock)
        except RuntimeError:
            emit("defer_to_main")
            return
        require(runtime()==plan["device"] and worker(pid)==token,"Changed device or controller")
        if read(ctrl/"status.json")["status"]!="waiting_for_earlier_jobs":
            emit("defer_to_main")
            return
        emit("four",script=sha(HERE/"full_turbo.py"))
        fd=lock.fileno()
        try:
            subprocess.run([q.S1,"-Bu","full_turbo.py","run","four","--case",case,"--lease-fd",str(fd)],
                    pass_fds=(fd,),env=q.env(q.S1),cwd=HERE,check=True)
            proof=root/"turbo/four.json"
            d=read(proof)
            require(d["calls"]==9 and d["verified"] and d["steps"]==8 and d["seed"]==42,"Unverified onset")
            emit("verified",receipt=sha(proof),seconds=d["seconds"])
        except BaseException as e:
            emit("retry_in_main",error=repr(e)[:450])
            raise
if __name__=="__main__":main(*sys.argv[1:])
