"""CPU engineering pilot only. Reset history at raw075 for each intervention."""
from runtime import Policy, D, T, J, read
import sys, time, resource
import benchmark, world
from inputs import sha
from range_probe import INDEX
def main(device,model):
    assert __debug__ and device=='cpu' and sha(T/'inputs.json')==INDEX
    policy=Policy(model,device)
    frames=read(T/'inputs.json')['frames']
    state=read(J/'work/diff115/L1/rollout.json')['states'][75]
    xy=benchmark.actors(world.Scene(),state)
    items={r['name']:r for r in read(D/'pixels.json')['rows'] if r['raw']==75}
    rows=[]
    for k in ['actual','detail','sham','nine']:
        start=time.monotonic()
        policy.reset()
        s=policy.run(frames[15],items[k]['variant'],frames[0])
        row=benchmark.classify(s,xy)
        row.update(name=k,bgr=s['bgr'],s=time.monotonic()-start)
        print(row,flush=True)
        rows.append(row)
    data=dict(mode='cold_cpu',weight=policy.weight,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              model=model,stimuli=sha(D/'pixels.json'),code={p:sha(D/p) for p in ('runtime.py','run.sh','cold.py')},rows=rows)
    world.write(D/('cold_'+model+'.json'),data)
if __name__=='__main__':main(*sys.argv[1:])
