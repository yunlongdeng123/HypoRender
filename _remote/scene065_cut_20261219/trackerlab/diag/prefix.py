"""Compare three-past-frame prefix with the full-history run on the same GPU."""
import sys,time
import numpy as np
from runtime import Policy,torch
from sweep import D,T,J,read,sha,write,world,chain_step,samples,agree
from pathlib import Path
def run(policy,output=None,stub=False):
    rows=read(D/'pixels.json')['rows']
    idx=read(T/'inputs.json')
    seq=idx['frames']
    sc=world.Scene()
    state=read(J/idx['case']/'rollout.json')['states'][75]
    audits=None
    policy.reset()
    if not stub and policy.name=='uniad':
        # Retain the map origin and yaw convention of the full-history run.
        policy.agent.reference=policy.agent.zero=np.array(seq[0]['T_map_ego'])
    prior=[]
    for f in seq[12:15]:
        step=policy.run(f,f['variants']['actual'],seq[0])
        prior.append(dict(raw=f['raw'],bgr=step['bgr']))
    if not stub and policy.name!='sd':
        from shift import ShiftAudit
        from encoder import EncoderAudit
        audits=EncoderAudit(policy.model,policy.name),ShiftAudit(policy.model,policy.name)
    saved=policy.snapshot()
    obs=[]
    for mode,item in samples('image',policy.name,75,rows):
        if mode=='cold':continue
        policy.restore(saved)
        out=chain_step(policy,seq[15],item['variant'],seq[0],sc,state,mode,item,audits)
        out['prefix_steps']=3
        obs.append(out)
    controls=[agree(obs[0],x) for x in (obs[1],obs[-1])]
    if audits:
        for a in audits:a.close()
    return dict(observations=obs,history=prior,controls=controls,forwards=3+len(obs))

if __name__=='__main__':
    device,name,phase,path=sys.argv[1:]
    dest=Path(path)
    assert __debug__ and phase=='prefix' and device=='cuda' and D in dest.resolve().parents
    dest.mkdir(parents=True,exist_ok=False)
    tic=time.monotonic()
    policy=Policy(name,device)
    result=run(policy,dest)
    torch.cuda.synchronize()
    result.update(policy=name,weight=policy.weight,phase=phase,seconds=time.monotonic()-tic,
                  peak_mib=torch.cuda.max_memory_reserved()/2**20,torch=torch.__version__,
                  boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                  code={f.name:sha(f) for f in D.glob('*.py')},closed_loop=False)
    write(dest/'complete.json',result)
    print(name,phase,result['forwards'],result['seconds'],flush=True)
