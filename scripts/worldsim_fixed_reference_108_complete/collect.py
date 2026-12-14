from pathlib import Path
import json,os,subprocess,zipfile,re
import numpy as np
from PIL import Image
from common import *

FIELDS=['joint','delete_a9','static','a20','a20_alpha']

def pool_update(ids):
    index=read(POOL/'asset_index.json');allids=set(index['frame_ids']);sources=index['sources']
    for raw in ids:
        src=LOCAL/f'frames/{raw:03d}';dest=POOL/f'frames/{raw:03d}';dest.mkdir(exist_ok=True)
        for field in FIELDS:
            a=src/(field+'.png');b=dest/a.name
            if not b.exists():os.link(a,b)
            else:assert sha(a)==sha(b),(raw,field,'existing baseline changed')
        if raw not in allids:sources[str(raw)]={'source':src.relative_to(WS).as_posix(),'files':{k:sha(src/(k+'.png')) for k in FIELDS}}
        allids.add(raw)
    index.update(frame_ids=sorted(allids),frames=len(allids),sources=sources,target108_completed=len(set(ids)&set(TARGET)))
    write(POOL/'asset_index.json',index)
    notes={'119':'已认可整帧锚点'}
    for raw in ids:
        p=LOCAL/f'frames/{raw:03d}/provenance.json'
        if p.exists() and read(p).get('actor',{}).get('source')=='original_native_fallback':notes[str(raw)]='车辆后处理未通过，回退原生车辆；原始预测保留'
    data=dict(title=f'S1 固定外观参考扩散 · 当前最佳扩散基线 · {len(allids)}帧',root='../../research/S1_fixed_reference_baseline_20261205/frames',fields=FIELDS,available_frames=sorted(allids),baseline_kind='diffusion',baseline_status='current_best_by_user',frame_notes=notes)
    content='window.EXTENDED_ABC_DATA.datasets["S1_FIXED_REFERENCE19"]='+json.dumps(data,ensure_ascii=False)+';\n'+'''window.EXTENDED_ABC_DATA.datasets.S1_10.title="S1：D＋影域修正 · 当前最佳重建基线 · 10K";
window.EXTENDED_ABC_DATA.datasets.S1_10.baseline_kind="reconstruction";
'''
    p=PAGE/'s1_fixed_appearance_reference_19.js';tmp=p.with_suffix('.tmp');tmp.write_text(content,encoding='utf-8');tmp.replace(p)
    p=PAGE/'index.html';s=p.read_text(encoding='utf-8');s=re.sub(r'当前最佳扩散：固定外观参考 · \d+帧',f'当前最佳扩散：固定外观参考 · {len(allids)}帧',s)
    s=re.sub(r'固定外观参考扩散\d+帧已追加',f'固定外观参考扩散{len(allids)}帧已追加',s)
    a=s.index('<!-- fixed appearance reference baseline begin -->');b=s.index('<!-- fixed appearance reference baseline end -->',a);block=s[a:b]
    block=re.sub(r'(<h2>固定外观参考扩散 · 当前最佳扩散基线</h2>)<p>.*?</p>',lambda m:m[1]+f'<p>原定范围 raw000–099、112–119：{len(ids)}/108帧；保留范围外23帧，累计{len(allids)}帧。</p>',block,flags=re.S)
    block=block.replace('../../research/S1_fixed_reference_108_20261204/index.html','../../research/S1_fixed_reference_108_complete_20261205/index.html')
    s=s[:a]+block+s[b:];tmp=p.with_suffix('.tmp');tmp.write_text(s,encoding='utf-8');tmp.replace(p)

def collect():
    prior=read(LOCAL/'collection.json')['frame_ids'] if (LOCAL/'collection.json').exists() else []
    script=f'''
from pathlib import Path
import json,zipfile,hashlib,time
r=Path({REMOTE!r});p=r/'run/progress_C.json'
ids=json.loads(p.read_text())['frame_ids'] if p.exists() else list(range(41))+list(range(112,120));old={prior!r};files=[]
for raw in ids:
 if raw in old:continue
 for p in (r/f'run/exports/C/{{raw:03d}}').glob('*'):
  if p.is_file():files.append((p,f'frames/{{raw:03d}}/'+p.name))
for name in ['status.json','active_child.json','contract.json','reuse_audit.json','postprocess_versions.json','smoke_acceptance.json','formal_entry_replay.json','inference_ledger.json','source_validation.json','controller_launch.json']:
 p=r/name
 if p.exists():files.append((p,name))
for name in ['metrics','texture_metrics','smoke_metrics']:
 for p in (r/name).glob('*.json'):files.append((p,name+'/'+p.name))
p=r/f'collection_{{time.time_ns()}}.zip'
with zipfile.ZipFile(p,'w',zipfile.ZIP_DEFLATED) as z:
 for f,name in files:z.write(f,name)
print(json.dumps(dict(ids=ids,path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())))
'''
    info=json.loads(ssh(script));target=LOCAL/'transfers'/Path(info['path']).name;target.parent.mkdir(exist_ok=True)
    subprocess.run(['scp','wm-vgpu-1011:'+info['path'],str(target)],check=True);assert sha(target)==info['sha256']
    with zipfile.ZipFile(target) as z:assert z.testzip() is None;z.extractall(LOCAL)
    for raw in info['ids']:
        folder=LOCAL/f'frames/{raw:03d}'
        for field in FIELDS:
            with Image.open(folder/(field+'.png')) as im:im.load();assert im.size==(480,320)
    pool_update(info['ids']);write(LOCAL/'collection.json',dict(frame_ids=info['ids'],last_transfer=info,updated_unix=time.time()))
    print('collected',len(info['ids']),flush=True)

if __name__=='__main__':collect()
