"""Install and verify a pinned official Wan VACE Diffusers snapshot. No executable remote code."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib,os,shutil,time,json,sys,requests
D=Path('/root/autodl-tmp/_wsjob/s2_zero_20270102')
H=Path(__file__).resolve().parent
REV='ec4d2cb062b548996b179d493fdd05340de702a1'
REPO='Wan-AI/Wan2.1-VACE-1.3B-diffusers'
OUT=Path('/root/autodl-tmp/models')/REPO/REV
def get_files():
    m=D/(REPO.split('/')[-1]+'.json')
    if not m.exists():
        r=requests.get('https://huggingface.co/api/models/'+REPO+'/revision/'+REV+'?blobs=true',timeout=30)
        r.raise_for_status();m.write_bytes(r.content)
    model=json.loads(m.read_bytes())
    assert model['sha']==REV and model['id']==REPO
    rows=[r for r in model['siblings'] if not r['rfilename'].startswith(('assets/','.'))]
    assert len(rows)==18 and sum(r['size'] for r in rows)==19037149629
    return rows
def check(row,path):
    assert path.stat().st_size==row['size'],path
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    if 'lfs' in row:assert h.hexdigest()==row['lfs']['sha256'],path
    else:assert hashlib.sha1(f"blob {row['size']}\0".encode()+path.read_bytes()).hexdigest()==row['blobId']
    return dict(name=row['rfilename'],size=row['size'],sha256=h.hexdigest(),git_blob=row['blobId'])
def download(row):
    name=row['rfilename'];p=OUT/name;n=row['size']
    assert p.resolve()==p and p.is_relative_to(OUT)
    if p.is_file():return check(row,p)
    assert '--verify' not in sys.argv
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix(p.suffix+'.part')
    url='https://huggingface.co/'+REPO+'/resolve/'+REV+'/'+name
    errors=0
    while (a:=tmp.stat().st_size if tmp.exists() else 0)<n:
        assert shutil.disk_usage(OUT).free>11000000000
        b=min(n,a+(128<<20))-1
        try:
            with requests.get(url,headers={'Range':f'bytes={a}-{b}','Accept-Encoding':'identity'},stream=True,timeout=(18,65)) as r:
                if r.status_code not in [200,206]:raise ValueError(r.status_code)
                if r.status_code==206:
                    if not r.headers.get('Content-Range','').startswith(f'bytes {a}-'):raise ValueError('range')
                elif a>0:raise ValueError('resume refused')
                with tmp.open('ab') as f:
                    for block in r.iter_content(1<<20):
                        assert f.tell()+len(block)<=n
                        f.write(block)
            if tmp.stat().st_size<=a:raise ValueError('empty')
            errors=0
            print('progress',name,tmp.stat().st_size,n,flush=True)
        except (requests.RequestException,ValueError) as ex:
            errors+=1
            print('retry',errors,name,a,type(ex).__name__,str(ex)[:16] if type(ex) is ValueError else '',flush=True)
            if errors>=8:raise RuntimeError(name) from None
            time.sleep(min(30,2*errors))
    result=check(row,tmp)
    tmp.rename(p);print('VERIFIED',name,n,flush=True)
    return result
def main():
    assert __debug__ and not Path('/dev/nvidia0').exists()
    rows=get_files()
    OUT.mkdir(exist_ok=True,parents=True)
    need=sum(row['size'] for row in rows if not (OUT/row['rfilename']).exists())
    assert shutil.disk_usage(OUT).free>need+11000000000
    with ThreadPoolExecutor(max_workers=5) as pool:
        docs=list(pool.map(download,sorted(rows,key=lambda r:-r['size'])))
    out=dict(model=REPO,revision=REV,bytes=sum(r['size'] for r in docs),files=docs)
    receipt=H/'wan.json'
    if '--verify' in sys.argv or receipt.exists():assert json.loads(receipt.read_bytes())==out
    else:receipt.write_text(json.dumps(out,indent=2)+'\n')
    print('WAN_VERIFIED',len(docs),out['bytes'])
if __name__=='__main__':main()
