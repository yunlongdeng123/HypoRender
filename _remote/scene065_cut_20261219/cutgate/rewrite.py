"""Build a fresh, independent, two-image PE request per target. Never import GPU packages in preflight."""
from plan import F,D,need,read,save,sha,stem,STAGES
from pathlib import Path
import sys,time,json
from PIL import Image
ROOT=Path('/dev/shm/scene065_pe')
SYS='e378fea686a1431581ba4c654d332ae96adad633f144ae738ec8ce9c4fd66439'
MODEL='Qwen/Qwen-Image-2.1-PE-I2I'
REV='72927bc08afc99b7888ceb7d7d51a12db3700bbd'
def call(stage):
    inputs=D/stage/'input'
    dest=D/stage/'prompts'
    jobs=read(inputs/'jobs.json')
    need([j['raw'] for j in jobs]==STAGES[stage],'wrong stage')
    proofs=read(F/'model_source.json')['files']
    need(all(x['repo']==MODEL and x['revision']==REV for x in proofs),'revision')
    need(read(F/'verified.json')=={r['file']:r['verified_sha256'] for r in proofs},'model receipt')
    work=[]
    for j in jobs:
        i=j['raw']
        path=inputs/stem(i)/'request.json'
        need(read(path)==j and [sha(j[k]) for k in ('target','reference')]==j['inputs'],'PE input drift')
        p=dest/(stem(i)+'.json')
        h=sha(path)
        if p.is_file():
            old=read(p)
            need(old['request_sha256']==h and old['inputs']==j['inputs'] and old['revision']==REV,'stale PE')
        else: work.append((j,h,p))
    print(len(work),'new PE jobs')
    if not work: return
    need(sha(ROOT/'system_prompt.txt')==SYS and all((ROOT/x['file']).stat().st_size==x['bytes'] for x in proofs),'stage first')
    import torch
    from transformers import AutoProcessor,AutoModelForImageTextToText
    torch.manual_seed(42)
    free,total=torch.cuda.mem_get_info()
    need(free>9600*1024**2,'memory')
    # Place PE on the idle card when it fits. Keep the same model, precision and batching.
    resident=free>=22.5*2**30
    print('PE resident',resident,flush=True)
    torch.cuda.set_per_process_memory_fraction((22.4 if resident else 7.5)*2**30/total)
    model=AutoModelForImageTextToText.from_pretrained(ROOT,dtype=torch.bfloat16,local_files_only=True,
                  device_map='auto',max_memory={0:('20GiB' if resident else '4GiB'),'cpu':'30GiB'}).eval()
    processor=AutoProcessor.from_pretrained(ROOT,local_files_only=True)
    processor.tokenizer.padding_side='left'
    system=(ROOT/'system_prompt.txt').read_text().strip()
    size=1 if resident else 4
    for offset in range(0,len(work),size):
        batch=work[offset:offset+size]
        messages=[]
        for j,_,_ in batch:
            user=[dict(type='image',image=Image.open(j[k]).convert('RGB')) for k in ('target','reference')]
            user.append(dict(type='text',text=j['request']))
            messages.append([dict(role='system',content=[dict(type='text',text=system)]),dict(role='user',content=user)])
        x=processor.apply_chat_template(messages,add_generation_prompt=True,tokenize=True,return_dict=True,
                       return_tensors='pt',enable_thinking=False,padding=True).to('cuda:0')
        need(x['image_grid_thw'].shape[0]==2*len(batch),'image count')
        t=time.monotonic()
        with torch.inference_mode():
            y=model.generate(**x,max_new_tokens=384,do_sample=False,use_cache=True)
        torch.cuda.synchronize()
        dt=time.monotonic()-t
        for (j,h,p),tokens in zip(batch,y[:,x['input_ids'].shape[1]:]):
            text=processor.tokenizer.decode(tokens,skip_special_tokens=True).split('</think>')[-1].strip()
            a=json.loads(text[text.index('{'):text.rindex('}')+1])
            need(isinstance(a['rewritten_prompt'],str) and len(a['rewritten_prompt'])>20,'invalid rewrite')
            save(p,dict(raw=j['raw'],inputs=j['inputs'],request=j['request'],request_sha256=h,model=MODEL,
                      system_sha256=SYS,revision=REV,answer=a,batch_seconds=dt,batch_size=len(batch),
                      do_sample=False,thinking=False,max_new_tokens=384,seed=42,prefer_resident=resident))
            print('PE complete',j['raw'],dt,flush=True)
        del x,y,tokens
if __name__=='__main__':
    need(len(sys.argv)==3 and sys.argv[2]=='--gpu','manual GPU step')
    call(sys.argv[1])
