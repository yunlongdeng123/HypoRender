"""ReCam venv worker. Parent process owns admission. Does not import OpenCV or the driving model."""
import json,sys,os,time,hashlib,tempfile
from pathlib import Path

D=Path(__file__).resolve().parent
J=D.parent
R=J/'recam'
sys.path.insert(0,str(R))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def verify(req):
    rows=req['inputs']
    keys=[v['raw'] for v in rows]
    if not 1<=len(keys)<=17 or keys!=list(range(keys[0],keys[-1]+1)):
        raise ValueError('invalid history')
    out=Path(req['out'])
    if out.resolve()!=out or not D/'runs' in out.parents or out.exists(): raise ValueError('unsafe destination')
    for k in rows:
        for field in ['source','condition']:
            p=Path(k[field])
            if p.resolve()!=p or J not in p.parents or f"raw{k['raw']:03}" not in p.parts or p.name!='front.png':
                raise ValueError('input path')
            if sha(p)!=k[field+'_sha256']: raise ValueError('pixel hash')
    return [dict(raw=v['raw'],source=Path(v['source']),condition=Path(v['condition'])) for v in rows],out

def main():
    if not __debug__ or not os.environ.get('RECAM_CONTROLLED_RUN'):raise RuntimeError('launch via runner.py')
    answer=os.fdopen(os.dup(1),'w',buffering=1)
    os.dup2(2,1)
    from guided import denoise
    import torch,serve
    pipe=None
    for line in sys.stdin:
        req=json.loads(line)
        rows,out=verify(req)
        if pipe is None:pipe=serve.load()
        began=time.monotonic()
        images,peak=denoise(pipe,rows,'source',121,12)
        torch.cuda.synchronize()
        seconds=time.monotonic()-began
        if len(images)!=len(rows): raise ValueError('decoder count')
        verify(req)
        # The stage directory is on the local instance SSD. Only completed jobs become visible.
        out.parent.mkdir(parents=True,exist_ok=True)
        tmp=Path(tempfile.mkdtemp(dir=out.parent,prefix='.partial_'+out.name+'_'))
        outputs=[]
        keep=range(len(rows)) if req['review_clip'] else [len(rows)-1]
        for k in keep:
            raw=rows[k]['raw']
            p=tmp/f'raw{raw:03}.png'
            with p.open('xb') as f:images[k].save(f,format='PNG')
            outputs.append(dict(raw=raw,sha256=sha(p),latest_input=rows[-1]['raw'],
                                uses_future=raw<rows[-1]['raw'],position=(121-len(rows))//2+k))
        rec=dict(request=req,outputs=outputs,weights=serve.EXPECTED,steps=12,seed=0,grid=121,
                 seconds=seconds,peak_reserved=peak,gpu=torch.cuda.get_device_name(),
                 boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip())
        with (tmp/'receipt.json').open('x') as f:json.dump(rec,f,allow_nan=False,sort_keys=True)
        tmp.rename(out)
        print(json.dumps(dict(out=str(out),digest=sha(out/'receipt.json'))),file=answer,flush=True)

if __name__=='__main__':main()
