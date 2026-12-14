"""57帧实验的可重入CPU接线；模型输出、复用和合成独立记账。"""
from __future__ import annotations

import copy
import hashlib
import os
import shutil
import time
from pathlib import Path

from PIL import Image

from .reference_probe import conditions, image_info, prediction, read, write


def normalize_assets(root, source):
    root, source = Path(root), Path(source)
    copy_path = root / "assets/roi_manifest.json"
    if not copy_path.exists():shutil.copy2(source/"roi/input_manifest.json",copy_path)
    for raw in (134,170):
        p=root/f"assets/{raw:03d}/original_object_postprocess.json"
        if not p.exists():continue
        original=read(p)
        if "pipeline_sha256" in original:continue
        # 旧人工接受素材只提供A组来源；新预测显式采用已有全画布处理器。
        shutil.copy2(p,p.with_suffix('.accepted_source.json'))
        template=read(source/"vehicle/final/raw112.json")
        policy={"raw":raw,"layer":"a20","pipeline_sha256":template["pipeline_sha256"],
                "kind":"new_prediction_policy_for_former_accepted_asset",
                "source":str(source/"vehicle/final/raw112.json"),"same_frame_upper_preservation":False}
        write(p,policy)


def reuse_C(root, manifest, job, call):
    root=Path(root)
    source_job=next(j for j in manifest["jobs"] if j["group"]=="C" and j["raw"]==job["raw"] and j["layer"]==job["layer"])
    src=root/source_job["output"]
    previous=read(src.with_suffix('.json'))
    if previous.get("status")!="prediction_complete":raise ValueError("C 对照尚未完成")
    source_call=previous["effective_call"]
    for key in ("prompt","seed","num_inference_steps","sampling","model_recipe"):
        if call[key]!=source_call[key]:raise ValueError(f"C/D复用的{key}不同")
    a=[hashlib.sha256((root/x['path']).read_bytes()).hexdigest() for x in call['ordered_images']]
    b=[hashlib.sha256((root/x['path']).read_bytes()).hexdigest() for x in source_call['ordered_images']]
    if a!=b:raise ValueError("C/D模型条件并非逐字节相同")
    call=copy.deepcopy(call)
    call['actual_image_metadata']=[image_info(root/x['path']) for x in call['ordered_images']]
    record=copy.deepcopy(previous)
    record.update(job=job,effective_call=call,generated_here=False,seconds=0,new_inference_steps=0,
                  reused_from=source_job['output'],reuse_reason='identical effective model inputs; no valid local history')
    dest=root/job['output'];dest.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(src,dest)
    write(dest.with_suffix('.json'),record)


def complete_pairs(root, group):
    from .native_reference_composition import compose
    root=Path(root);m=read(root/'manifest.json')
    ids=m.get('frame_ids',sorted({j['raw'] for j in m['jobs']}))
    ready=[];fallback=[]
    for raw in ids:
        paths=[root/prediction(group,layer,raw) for layer in ('static','a20')]
        if not all(p.is_file() and p.with_suffix('.json').is_file() for p in paths):continue
        dest=root/f'exports/{group}/{raw:03d}'
        if not (dest/'provenance.json').is_file():
            if dest.exists():raise ValueError(f"保留不完整旧合成现场，需先核查：{dest}")
            stage=root/f'composition_staging/{group}_{raw:03d}_{os.getpid()}_{time.time_ns()}'
            compose(root,Path(m['native_source']),group,raw,stage,allow_partial_smoke=m.get('engineering_only',False))
            dest.parent.mkdir(parents=True,exist_ok=True)
            (stage/f'{raw:03d}').replace(dest)
        if not (dest/'a20_alpha.png').exists():
            with Image.open(dest/'a20.png') as image:
                temp=dest/'a20_alpha.tmp';image.getchannel('A').save(temp,format='PNG');temp.replace(dest/'a20_alpha.png')
        receipt=read(dest/'provenance.json')
        if receipt.get('actor',{}).get('source')=='original_native_fallback':fallback.append(raw)
        ready.append(raw)
    records=[]
    for j in m['jobs']:
        if j['group']!=group or j['bypass']:continue
        p=(root/j['output']).with_suffix('.json')
        if p.exists() and read(p).get('status')=='prediction_complete':records.append(read(p))
    result={'group':group,'frame_ids':ready,'frames':len(ready),
            'generated_calls':sum(x.get('generated_here',True) for x in records),
            'reused_calls':sum(not x.get('generated_here',True) for x in records),
            'new_steps':sum(x['num_steps'] for x in records if x.get('generated_here',True)),
            'native_actor_fallback_frames':fallback,'updated_unix':time.time()}
    write(root/f'progress_{group}.json',result)
    return result
