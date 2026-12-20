"""Check stage transitions using the exact cutgate -> ReCam production receipts."""
from plan import D,J,STAGES,save,read,sha,need,stem
import sys
sys.path.insert(0,str(J/'recamguard'))
from guard import readiness

def approved(stage):
    info=readiness(stage)
    need(not info['rejected'] and info['approved']==len(STAGES[stage]),'Qwen admission failed '+str(info['rejected']))
    keys={stem(i):sha(D/stage/'admitted'/stem(i)/'receipt.json') for i in STAGES[stage]}
    save(D/stage/'validated.json',dict(stage=stage,admission=keys,ready=True))
    return keys

def handoff(target):
    prev={'short':'probe','episode':'short'}[target]
    approved(prev)
    rec=J/'recamguard/runs/v1'
    p=rec/prev/'summary.json'
    need(read(p)['ready'] is True,'ReCam predecessor')
    # Require the full independent cold replay before the long Qwen batch.
    if target=='episode':
        s=read(rec/'smoke.json')
        need(s['cold_exact'] and s['seconds']>=600 and s['prior']==sha(p),'video recovery')
        cold=read(D/'cold.json')
        need(cold['exact'] and cold['seconds']>=600 and cold['short']==sha(D/'short/validated.json'),'image recovery')
if __name__=='__main__':
    if sys.argv[1]=='check': approved(sys.argv[2])
    else: handoff(sys.argv[1])
