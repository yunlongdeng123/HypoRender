"""Same disjoint CPU check for the guarded subset. Independent of the four historical holdout frames."""
from guard import *
import train_check as test
folder=D/'stable'
def run():
    p=read(REC/'preserve.json')
    assert sha(folder/'plan.npz')==p['plan'] and p['reference']==sha(D/'plan.npz')
    assert read(REC/'preserve_check.json')['limits_exceeded']==0
    (folder/'records').mkdir(exist_ok=True)
    inputs=read(REC/'fit.json')
    inputs.update(plan=p['plan'],chosen=p['chosen'],original=p['reference'])
    save(folder/'records/fit.json',inputs)
    test.D=folder;test.REC=folder/'records'
    test.check()
    result=read(folder/'records/check.json')
    save(REC/'subset_check.json',result)
if __name__=='__main__':run()
