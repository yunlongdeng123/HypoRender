"""Boundary adapter for a single GPU. Segment scheduling and training are separate processes."""
import math
from pathlib import Path
import online_cache as oc

def boundary(root,checkpoint,produce):
    """Call after the student process releases the GPU. Produce returns reviewed input files.
    The callable must render the supplied student file anew. Never fabricate an approval.
    """
    import json
    path=Path(checkpoint).absolute()
    state=json.loads(Path(str(path)+'.json').read_bytes())
    step=state['step']
    oc.check(oc.due(step) and state['status']=='COMPLETE_STATE_SAVED' and state['method']=='SH',
             'native SH refresh boundary required')
    h=oc.sha(path)
    oc.check(h==state['sha256'] and path.stat().st_size==state['bytes'],'invalid parent')
    spec=produce(path,step,h)
    oc.check(spec['step']==step and spec['student_sha256']==h and Path(spec['student_file'])==path,
             'wrong refresh source')
    receipt=oc.publish(root,spec)
    return dict(step=step,cursor=0,receipt=receipt)

class Window:
    """Attach only to a separately versioned post-35K training branch."""
    def __init__(self,root,state,completed):
        self.root=root
        self.receipt=state['receipt']
        self.start=self.receipt['step']
        self.completed=completed
        self.cursor=state['cursor']
        oc.check(completed==state['step'] and type(self.cursor) is int and 0<=self.cursor<=completed-self.start,
                 'missing, future or invalid cursor')
        self.rows=oc.restore(root,self.receipt,completed)['samples']
        self.used=False
    def pending(self):
        oc.check(self.completed<self.start+oc.PERIOD and not self.used,'new refresh or optimizer step required')
        return dict(self.rows[self.cursor%len(self.rows)])
    def inject(self,pred,static,identity,weight):
        """After native backward and any unscale. No call for withheld or unaudited batches."""
        row=self.pending()
        oc.check(all(identity[k]==row[k] for k in ('raw','camera','index','pose_sha256')),'unexpected camera')
        loss,grads,n=oc.consume(self.root,self.receipt,self.completed,self.cursor%len(self.rows),
                   pred,static,**{k:identity[k] for k in ('raw','camera','index','pose_sha256')})
        merge(static,grads,weight)
        self.used=True
        return float(loss),n
    def advance(self,completed):
        """Call exactly once per successful native update. May skip a teacher sample."""
        oc.check(completed==self.completed+1<=self.start+oc.PERIOD,'wrong optimizer step')
        self.cursor+=int(self.used)
        self.completed=completed
        self.used=False
        return self.snapshot()
    def snapshot(self):
        oc.check(not self.used,'cannot checkpoint a pending gradient')
        return dict(step=self.completed,cursor=self.cursor,receipt=self.receipt)

def merge(static,grads,weight):
    """Commit just the two approved static gradients after validating both."""
    import torch
    oc.check(math.isfinite(weight) and weight>0 and set(grads)==set(oc.ALLOWED),'invalid gradient contract')
    commit=[]
    with torch.no_grad():
        for key,g in grads.items():
            v=getattr(static,key.split('.')[1])
            oc.check(v.grad is not None and v.is_leaf and g.shape==v.shape and g.dtype==v.dtype
                     and g.device==v.device,'invalid static tensor')
            update=v.grad.add(g,alpha=weight)
            oc.check(torch.isfinite(update).all().item(),'non-finite update')
            commit.append((v,update))
        for v,update in commit:v.grad.copy_(update)

