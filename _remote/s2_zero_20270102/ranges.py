"""Finish interrupted large HTTPS downloads in bounded ranges on the experiment SSD."""
from pathlib import Path
import os,sys,shutil,time,hashlib,requests,random
from concurrent.futures import ThreadPoolExecutor,as_completed
sys.path.insert(0,str(Path(__file__).resolve().parent))
import weights as w
def get(job):
    row,start,stop=job
    p=w.OUT/row['rfilename']
    url='https://huggingface.co/'+w.REPO+'/resolve/'+w.REV+'/'+row['rfilename']
    tmp=w.D/'ranges'/(p.name+f'.{start}-{stop}')
    need=stop-start+1
    for retry in range(15):
        assert shutil.disk_usage(w.D).free>12_000_000_000
        at=tmp.stat().st_size if tmp.exists() else 0
        assert 0<=at<=need
        if at==need:return tmp
        try:
            with requests.get(url,headers={'Range':f'bytes={start+at}-{stop}','Accept-Encoding':'identity'},
                              stream=True,timeout=(8,14)) as r:
                if r.status_code!=206 or r.headers.get('Content-Range')!=f"bytes {start+at}-{stop}/{row['size']}":
                    raise ValueError('bad range or status')
                with tmp.open('ab') as f:
                    for b in r.iter_content(1<<18):
                        assert f.tell()+len(b)<=need
                        f.write(b)
            if tmp.stat().st_size==need:return tmp
        except (requests.RequestException,ValueError):
            time.sleep(min(15,1+retry)+random.random())
    raise RuntimeError(str(tmp))
def main():
    assert __debug__ and not Path('/dev/nvidia0').exists()
    (w.D/'ranges').mkdir(exist_ok=True)
    jobs=[];pending=[]
    for row in w.get_files():
        p=w.OUT/row['rfilename']
        if p.is_file():continue
        tmp=p.with_suffix(p.suffix+'.part')
        assert tmp.is_file() and tmp.resolve()==tmp and p.suffix=='.safetensors'
        begin=tmp.stat().st_size;end=row['size']
        assert 0<begin<=end
        chunk=32<<20
        spans=[(row,i,min(end,i+chunk)-1) for i in range(begin,end,chunk)]
        pending.append((p,tmp,row,begin,spans));jobs.extend(spans)
    assert shutil.disk_usage(w.D).free>2*sum(end-begin+1 for row,begin,end in jobs)+11000000000
    print('segments',len(jobs))
    results={}
    with ThreadPoolExecutor(max_workers=10) as ex:
        tasks={ex.submit(get,j):j for j in jobs}
        for k,f in enumerate(as_completed(tasks),1):
            row,a,b=tasks[f]
            results[row['rfilename'],a]=f.result()
            if k%8==0 or k==len(jobs):print('complete',k,len(jobs),shutil.disk_usage(w.D).free,flush=True)
    for p,tmp,row,begin,spans in pending:
        assert tmp.stat().st_size==begin and not p.exists()
        with tmp.open('ab') as dst:
            for spec,a,b in spans:
                assert dst.tell()==a
                segment=results[row['rfilename'],a]
                with segment.open('rb') as src:shutil.copyfileobj(src,dst,2<<20)
            dst.flush();os.fsync(dst.fileno())
        w.check(row,tmp);tmp.rename(p)
        print('verified',row['rfilename'])
        for spec,a,b in spans:results[row['rfilename'],a].unlink()
    w.main()
if __name__=='__main__':main()
