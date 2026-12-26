"""The native reader also rewrites its input transformation. Preserve its output,
verify numerical identity, and restore the exact old input before the next stage."""
from isolate import *
import time
import numpy as np
def reset(name,tag):
    root,r=setup(name)
    orig=B/'inputs/transform_matrix.txt'
    actual=r/'inputs/transform_matrix.txt'
    assert not actual.is_symlink() and not actual.samefile(orig)
    pin=read(root/'build.json')['files']['inputs/transform_matrix.txt']
    assert sha(orig)==pin
    a,b=np.loadtxt(orig),np.loadtxt(actual)
    delta=float(abs(a-b).max())
    assert a.shape==b.shape==(4,4) and delta<1.e-9 and np.array_equal(a.astype('f'),b.astype('f'))
    record=root/'loader'
    record.mkdir(exist_ok=True)
    snapshot=record/(tag+'.txt')
    if snapshot.exists():
        assert sha(actual) in [pin,sha(snapshot)]
    else:
        shutil.copyfile(actual,snapshot)
        save(record/(tag+'.json'),dict(source=pin,export=sha(snapshot),max_abs=delta,float32_equal=True))
    if sha(actual)!=pin:
        t=actual.with_suffix('.sealed')
        shutil.copyfile(orig,t)
        os.replace(t,actual)
    assert sha(actual)==pin
    print(tag,delta,flush=True)

def watch(name):
    root,r=setup(name)
    for stage in ('test_R','replay','test_SH','preview','formal_R','formal_SH','holdout'):
        until=time.monotonic()+4200
        while not (root/'job'/stage/'effective_protocol.json').exists():
            if (root/'worker.exit').exists():return
            if time.monotonic()>=until:raise TimeoutError(stage)
            time.sleep(1)
        reset(name,stage)
if __name__=='__main__':watch(sys.argv[1])
