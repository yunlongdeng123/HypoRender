"""Requeue at the next whole-stream boundary if the prior handoff missed it."""
import os
import signal
import sys
from tri_series import LOG
from tri_run import LEASE,q,require,save,sha
import lateral_warp_queue as warp
import lateral_surface_queue as previous

def main():
    job,name=sys.argv[1:]
    require(name.isidentifier(),"Bad key")
    if job=="review":
        from lateral_review_queue import finish
        return finish("warp","lateral_warp02",name)
    require(job=="after_left","Only the left-view boundary is supported")
    warp.driver().prepare()
    logs=LOG/name
    logs.mkdir(exist_ok=False)
    def stop(*_):
        raise RuntimeError("Interrupted")
    signal.signal(signal.SIGTERM,stop)
    save(logs/"status.json",dict(pid=os.getpid(),stage="waiting",keep_on=True,retry=sha(__file__)))
    try:
        with previous.boundary(logs),LEASE.open("rb") as lease:
            q.lock(lease)
            warp.execute(logs,lease)
    except Exception as e:
        save(logs/"status.json",dict(pid=os.getpid(),stage="failed",error=str(e)[-310:],keep_on=True))
        raise


if __name__=="__main__":main()
