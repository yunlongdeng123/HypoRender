"""Actual PE-I2I paired-image prompt generation. Emit only structured answers."""
from pathlib import Path
from hashlib import sha256
import json,sys,time
import torch
from PIL import Image
from transformers import AutoProcessor,AutoModelForImageTextToText

D=Path(__file__).resolve().parent
ROOT=Path('/dev/shm/scene065_pe')
fixed=D/'fixed'
out=D/'prompts'
out.mkdir(exist_ok=True)
def read(p):
    return json.loads(p.read_bytes())
def sha(p):
    return sha256(p.read_bytes()).hexdigest()
manifest=read(fixed/'manifest.json')
files=read(D/'model_source.json')['files']
assert read(D/'verified.json')=={r['file']:r['verified_sha256'] for r in files}
assert all(r['revision']=='72927bc08afc99b7888ceb7d7d51a12db3700bbd' for r in files)
assert [j['raw'] for j in manifest['jobs']]==[45,60,75,95]
todo=[j for j in manifest['jobs'] if not (out/('raw%03d.json'%j['raw'])).exists()]
if not todo:
    sys.exit(0)
assert all((ROOT/r['file']).stat().st_size==r['bytes'] for r in files)
torch.manual_seed(42)
free,total=torch.cuda.mem_get_info()
assert free>9600*1024**2
torch.cuda.set_per_process_memory_fraction((7.5*1024**3)/total)
model=AutoModelForImageTextToText.from_pretrained(ROOT,dtype=torch.bfloat16,local_files_only=True,
                        device_map='auto',max_memory={0:'4GiB','cpu':'30GiB'}).eval()
processor=AutoProcessor.from_pretrained(ROOT,local_files_only=True)
processor.tokenizer.padding_side='left'
system=(ROOT/'system_prompt.txt').read_text().strip()
messages=[]
hashes=[]
for j in todo:
    paths=[fixed/j['primary'],fixed/manifest['references']['a17']]
    h=[sha(p) for p in paths]
    assert h==[j['new_source_binding'][k] for k in ('input_sha256','fixed_reference_sha256')]
    content=[dict(type='image',image=Image.open(p).convert('RGB')) for p in paths]
    content.append(dict(type='text',text=j['prompt']))
    hashes.append(h)
    messages.append([dict(role='system',content=[dict(type='text',text=system)]),dict(role='user',content=content)])
inputs=processor.apply_chat_template(messages,add_generation_prompt=True,tokenize=True,
                   return_dict=True,return_tensors='pt',enable_thinking=False,padding=True).to('cuda:0')
assert inputs['image_grid_thw'].shape[0]==2*len(todo)
print('PE batch',len(todo),inputs['input_ids'].shape,inputs['image_grid_thw'].tolist(),flush=True)
start=time.time()
with torch.inference_mode():
    result=model.generate(**inputs,max_new_tokens=384,do_sample=False,use_cache=True)
torch.cuda.synchronize()
seconds=time.time()-start
N=inputs['input_ids'].shape[1]
for h,j,tokens in zip(hashes,todo,result[:,N:]):
    answer=processor.tokenizer.decode(tokens,skip_special_tokens=True).split('</think>')[-1].strip()
    answer=json.loads(answer[answer.index('{'):answer.rindex('}')+1])
    assert isinstance(answer['rewritten_prompt'],str) and len(answer['rewritten_prompt'])>20
    meta=dict(raw=j['raw'],request=j['prompt'],inputs=h,answer=answer,revision=files[0]['revision'],
              model=files[0]['repo'],seed=42,thinking=False,do_sample=False,max_new_tokens=384,
              system_sha256=sha(ROOT/'system_prompt.txt'),batch_size=len(todo),batch_seconds=seconds,
              peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,kind='fixed_reference_first_target_second_appearance')
    dest=out/('raw%03d.json'%j['raw'])
    with dest.open('x') as f:
        json.dump(meta,f,ensure_ascii=False,indent=2)
    print('rewritten',j['raw'],len(answer['rewritten_prompt']),flush=True)

