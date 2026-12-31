"""Fill a disjoint range of CPU score blocks using the very same frozen evaluator."""
from pathlib import Path
import os,sys,types,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import score_scan as sc
start,stop=map(int,sys.argv[1:])
assert 0<=start<stop<=20 and len(os.sched_getaffinity(0))==1
ctx=sc.context(types.SimpleNamespace(test=False,verify=False))
sys.path.insert(0,str(sc.e.H/'init_eval'))
import photo as ph
assert Path(ph.__file__)==sc.e.H/'init_eval/photo.py' and ph.vis.WEIGHTS==ctx['historical']['I10']['weights']
assert ph.torch.get_num_threads()==ph.torch.get_num_interop_threads()==1
net=ph.vis.network()
for path,raws in sc.groups(ctx)[start:stop]:
    if path.is_file():continue
    t=time.monotonic()
    with ph.torch.no_grad():doc=sc.capture(ctx,raws,net,ph)
    assert not ph.torch.cuda.is_initialized()
    doc['sha256']=sc.seal(doc)
    sc.photo.resources()
    data=(sc.json.dumps(doc,ensure_ascii=False,allow_nan=False,separators=(',',':'),sort_keys=True)+'\n').encode()
    tmp=path.with_suffix('.range_partial')
    with tmp.open('xb') as h:h.write(data)
    try:os.link(tmp,path)
    except FileExistsError:assert path.read_bytes()==data
    tmp.unlink()
    print(path.name,round(time.monotonic()-t,2),sc.photo.resources())
