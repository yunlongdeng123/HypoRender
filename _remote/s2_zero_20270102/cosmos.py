"""Record public file metadata and the actual anonymous access check, never accept third-party terms."""
from pathlib import Path
import json,requests,sys
H=Path(__file__).resolve().parent
assets=[
 ('nvidia/Cosmos-Transfer2.5-2B','dea7737ca29dd8d9086413c6dc5724b8250a0bb4','general/depth/626e6618-bfcd-4d9a-a077-1409e2ce353f_ema_bf16.pt'),
 ('nvidia/Cosmos-Reason1-7B','3210bec0495fdc7a8d3dbb8d58da5711eab4b423',''),
 ('nvidia/Cosmos-Predict2.5-2B','f176dc95b4a70f53ce01c4b302851595e7322b00','tokenizer.pth'),
 ('nvidia/Cosmos-Guardrail1','d6d4bfa899a71454a700907664f3e88f503950cf',''),
 ('Qwen/Qwen3Guard-Gen-0.6B','fada3b2f655b89601929198343c94cd2f64d93cc','')]
def main():
    out=[]
    for name,rev,pick in assets:
        r=requests.get(f'https://huggingface.co/api/models/{name}/revision/{rev}?blobs=true',timeout=25)
        r.raise_for_status();m=r.json();assert m['sha']==rev
        files=[dict(path=x['rfilename'],size=x['size'],sha256=x.get('lfs',{}).get('sha256'),git_blob=x['blobId'])
               for x in m['siblings'] if not pick or x['rfilename']==pick]
        assert files
        entry=dict(name=name,revision=rev,gate=m.get('gated'),files=files,bytes=sum(x['size'] for x in files))
        if name==assets[0][0]:
            assert files[0]['sha256']=='6b75300d71804e6d7d9d2b4dbddaab0aebbbd686042e4b021f7f2c9e939ff9ad'
            probe=requests.head(f'https://huggingface.co/{name}/resolve/{rev}/{pick}',timeout=25)
            entry.update(anonymous_status=probe.status_code,detail=probe.headers.get('X-Error-Code'))
        out.append(entry)
        print(name,len(files),entry['gate'],entry['bytes'])
    rec=dict(mode='metadata_only',variant='single_camera_depth',weights_downloaded=False,
             logical_bytes=sum(x['bytes'] for x in out),components=out)
    with (H/'cosmos.json').open('w') as f:json.dump(rec,f,sort_keys=True,indent=2);f.write('\n')
if __name__=='__main__':main()
