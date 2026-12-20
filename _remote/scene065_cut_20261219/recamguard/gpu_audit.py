"""Summarize actual device receipts. Export only metrics and a local comparison strip."""
import json,statistics
from pathlib import Path
from PIL import Image
from runner import sha,J,D,CASES,read,write,binding,rgb,require
from gates import box

C=J/'cutgate'
def measure(folder):
    calls=[json.loads(line) for line in (folder/'memory.jsonl').read_text().splitlines()]
    items=read(folder/'decision.json')
    keys=['raw','strategy','projection_s','patch_trials','unique_patches','original_projection_s','peak_reserved_gib','seconds','steps','transformer_forwards']
    for c in calls:
        require(c['steps']==c['transformer_forwards']==8,'recipe')
        require(c['status']=='prediction_complete' and sha(Path(c['record']))==c['receipt_sha256'],'call receipt')
    return dict(decision=sha(folder/'decision.json'),tried=len(calls),failed=items['failed'],
        calls=[{k:r[k] for k in keys if k in r} for r in calls],median=statistics.median(r['seconds'] for r in calls))

def image_stats():
    result={}
    for stage in ['probe','short']:
        keys=CASES[stage]
        pe=[read(C/stage/'prompts'/f'raw{i:03}.json') for i in keys]
        require([p['raw'] for p in pe]==keys and all(p['batch_size']==1 for p in pe),'PE')
        runs=sorted((C/stage).glob('try[0-9][0-9]'))
        if stage=='probe': runs.append(C/stage/'reference_only')
        stats=[(i,read(C/stage/'admitted'/f'raw{i:03}'/'receipt.json')) for i in keys
               if (C/stage/'admitted'/f'raw{i:03}'/'receipt.json').exists()]
        result[stage]=dict(pe_frames=keys,pe_seconds=sum(p['batch_seconds'] for p in pe),
            runs={path.name:measure(path) for path in runs},admitted=[i for i,r in stats],
            frames=[dict(raw=i,attempt=r['attempt'],iou=r['metrics']['shape']['iou'],temporal=r['metrics']['temporal'],
                         outside=r['metrics']['outside'],png=r['output_sha256']) for i,r in stats])
    paths=[C/s/'try01/groups/C/a17/raw075.png' for s in ('probe','short')]
    result['repeat075']=[sha(p) for p in paths]
    return result

def montage():
    # Frames in order, identical native pixel coordinates. No interpolation during evaluation.
    review=D/'runs/chroma1/short'
    doc=read(review/'review.json')
    origin=D/'runs/v1/short/end083'
    grid=Image.new('RGB',(4*480,320*17))
    require([item['raw'] for item in doc['rows']]==CASES['short'],'coverage')
    for j,item in enumerate(doc['rows']):
        i=item['raw'];b=binding('short',i)
        filename=f'raw{i:03}.png'
        require(item['after']==sha(review/filename) and item['prior']==sha(origin/'qwen_clean'/filename),'wrong frame')
        for col,p in enumerate([b['clean'],b['source'],origin/'clean_clean'/filename,review/filename]):
            grid.paste(Image.fromarray(rgb(p)),(col*480,j*320))
    path=review/'clip.jpg'
    grid.save(path,quality=95,subsampling=0)
    return dict(image=sha(path),cells=[480,320],columns=['clean','qwen','clean_clean','qwen_clean_chroma'],
        timestamps=CASES['short'],passes=doc['passes'],reject=[r['raw'] for r in doc['rows'] if r['reject']])

if __name__=='__main__':
    data=image_stats()
    data['preview']=montage() if (D/'runs/chroma1/short/review.json').exists() else None
    out=D/'runs/gpu_audit.json'
    write(out,data)
    print('image counts',len(data['short']['admitted']),data['preview'])
