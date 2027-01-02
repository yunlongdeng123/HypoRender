"""Acquire only S1 and the required Wan base components on the experiment volume."""
import os, json, hashlib, shutil, requests, time, sys, fcntl
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
H=Path(__file__).resolve().parent
M=Path('/root/autodl-tmp')
E=M/'_wsjob/s2_artifixer_20270102'
ART='nvidia/ArtiFixer'
WAN='Wan-AI/Wan2.1-T2V-1.3B-Diffusers'
REVS={ART:'4d82a1472e8cae0e7b40a96c7fdda6c35cc2f5fc',WAN:'0fad780a534b6463e45facd96134c9f345acfa5b'}
CK='artifixer-s1-1.3b.pt'
PIN='c0950c72ac9b4f37b0c552773834071f33b2b200c70c0012ef027c01f953c342'
SOURCE='753543c2b39090c54517b8ed59f7f7c72fffbd6d'
def base(repo):return M/'models'/repo/REVS[repo]
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()
def save(p,d):
    b=(json.dumps(d,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    if p.exists():assert p.read_bytes()==b,p
    else:
        with p.open('xb') as f:f.write(b)
def room():
    free=min(shutil.disk_usage(s).free for s in ('/',E,M/'models'))
    assert free>18_000_000_000
    return free
def segment(url,p,start,end,total):
    for retry in range(12):
        room()
        cur=start+(p.stat().st_size if p.exists() else 0)
        assert cur<=end+1
        if cur>end:return
        try:
            with requests.get(url,headers={'Range':f'bytes={cur}-{end}','Accept-Encoding':'identity'},timeout=(9,18),stream=True) as r:
                r.raise_for_status()
                if r.status_code==206:assert r.headers['Content-Range']==f'bytes {cur}-{end}/{total}'
                else:assert cur==0 and end+1==total and r.status_code==200
                with p.open('ab') as f:
                    for b in r.iter_content(1<<20):
                        assert start+f.tell()+len(b)<=end+1
                        f.write(b)
            if p.stat().st_size==end-start+1:return
        except requests.RequestException:time.sleep(min(10,1+retry))
    raise RuntimeError(p.name)
def download(repo,k,meta,prior,verify):
    row=meta[k];n=row['size'];url=f'https://huggingface.co/{repo}/resolve/{REVS[repo]}/{k}'
    p=base(repo)/k;p.parent.mkdir(parents=True,exist_ok=True)
    assert p.resolve()==p and p.is_relative_to(base(repo))
    shared=k in prior and row['blobId']==prior[k]['git_blob']
    def check(f):
        assert f.stat().st_size==n
        h=sha(f)
        if row.get('lfs'):assert h==row['lfs']['sha256']
        else:assert hashlib.sha1(f'blob {n}\0'.encode()+f.read_bytes()).hexdigest()==row['blobId']
        if k==CK:assert h==PIN and n==6715373203
        return h
    if not p.exists():
        assert not verify and room()>n+12_000_000_000
        if shared:
            src=M/'models'/old['model']/old['revision']/k
            assert check(src)==prior[k]['sha256'];os.link(src,p)
        else:
            tmp=p.with_name(p.name+'.part')
            if n<64<<20:segment(url,tmp,0,n-1,n)
            else:
                step=32<<20
                parts=[(E/f'{row["blobId"]}.{i}',i,min(n-1,i+step-1)) for i in range(0,n,step)]
                with ThreadPoolExecutor(max_workers=9) as pool:
                    jobs=[pool.submit(segment,url,f,i,j,n) for f,i,j in parts]
                    for count,job in enumerate(as_completed(jobs),1):
                        job.result()
                        if count%16==0:print('blocks',count,len(parts),room())
                with tmp.open('wb') as out:
                    for f,i,j in parts:
                        assert out.tell()==i and f.stat().st_size==j-i+1
                        with f.open('rb') as inp:shutil.copyfileobj(inp,out,4<<20)
            check(tmp);tmp.rename(p)
            if n>=64<<20:
                for f,i,j in parts:f.unlink()
    h=check(p);print(k,n,shared,room())
    return dict(file=k,size=n,sha256=h,shared=shared)
if __name__=='__main__':
    assert __debug__ and not Path('/dev/nvidia0').exists()
    lock=(E/'stage.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    old=json.loads((H.parent/'s2_zero_20270102/wan.json').read_bytes())
    prior={f['name']:f for f in old['files']}
    out={}
    for repo,keys in [(ART,[CK,'SHA256SUMS','README.md','config.json']),(WAN,['transformer/config.json','scheduler/scheduler_config.json','vae/config.json','vae/diffusion_pytorch_model.safetensors','text_encoder/config.json','tokenizer/special_tokens_map.json','tokenizer/spiece.model','tokenizer/tokenizer.json','tokenizer/tokenizer_config.json','model_index.json'])]:
        m=E/(repo.split('/')[-1]+'.json')
        if not m.exists():
            r=requests.get(f'https://huggingface.co/api/models/{repo}/revision/{REVS[repo]}?blobs=true',timeout=45)
            r.raise_for_status();m.write_bytes(r.content)
        data=json.loads(m.read_bytes());assert data['sha']==REVS[repo] and data['id']==repo
        index={r['rfilename']:r for r in data['siblings']}
        files=[download(repo,k,index,prior,'--verify' in sys.argv) for k in keys]
        out[repo]=dict(revision=REVS[repo],files=files)
    # SHA256SUMS in this revision lists Cosmos3 assets only. The pinned LFS OID is authoritative for S1 Wan.
    hashes={s.split()[1]:s.split()[0] for s in (base(ART)/'SHA256SUMS').read_text().splitlines() if s.strip()}
    assert PIN==out[ART]['files'][0]['sha256'] and (CK not in hashes or hashes[CK]==PIN)
    save(H/'assets.json',out)
    print('verified',room())
