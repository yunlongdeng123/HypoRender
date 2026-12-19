"""Use the same causal road cleanup, releasing transient raster buffers between 10Hz calls."""
import os,sys,json,gc,traceback
import clean
import torch

if __name__=='__main__':
    pipe=os.fdopen(os.dup(1),'w',buffering=1)
    os.dup2(2,1)
    cleaner=clean.Cleaner()
    for line in sys.stdin:
        try:
            answer=cleaner.respond(json.loads(line))
            gc.collect()
            torch.cuda.empty_cache()
            answer['idle_reserved']=torch.cuda.memory_reserved()
        except Exception as exc:
            traceback.print_exc()
            answer=dict(ok=False,error=str(exc))
        print(json.dumps(answer,allow_nan=False),file=pipe,flush=True)
