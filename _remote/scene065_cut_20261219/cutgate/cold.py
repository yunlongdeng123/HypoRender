"""Cold replay one accepted sample from short in a separate model process. Byte-exact decoded pixels."""
from plan import D,STAGES,sha,read,save,need,stem
import sys,shutil
from PIL import Image
import numpy as np

def setup():
    t=read(D/'short/validated.json')
    need(t['ready'],'short not ready')
    i=75
    a=D/'short/admitted'/stem(i)/'receipt.json'
    need(sha(a)==t['admission'][stem(i)],'stale approval')
    row=read(a)
    path=D/'short'/('try%02d'%row['attempt'])
    m=read(path/'manifest.json')
    job,=[j for j in m['jobs'] if j['raw']==i]
    dest=D/'cold'
    dest.mkdir(exist_ok=True)
    m['jobs']=[job]
    for key in (job['primary'],m['references'][job['layer']]):
        if not (dest/key).exists():shutil.copyfile(path/key,dest/key)
        need(sha(dest/key)==sha(path/key),'input changed')
    save(dest/'manifest.json',m)
    return path,dest,job

if __name__=='__main__':
    orig,dest,job=setup()
    if sys.argv[1]=='verify':
        x,y=[d/job['output'] for d in (orig,dest)]
        a,b=[read(f.with_suffix('.json')) for f in (x,y)]
        need(a['effective_call']==b['effective_call'] and np.array_equal(np.array(Image.open(x)),np.array(Image.open(y))),'cold replay failed')
        seconds=sum(read(f)['seconds'] for f in (D/'short').glob('try*/groups/C/a17/*.json'))+b['seconds']
        need(seconds>=600,'short GPU smoke < 600s')
        save(D/'cold.json',dict(exact=True,seconds=seconds,short=sha(D/'short/validated.json'),sha256=[sha(x),sha(y)]))
