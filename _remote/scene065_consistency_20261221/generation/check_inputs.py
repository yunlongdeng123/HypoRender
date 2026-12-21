"""CPU integration test. No video, weights or tensors are persisted."""
import gc
import hashlib
import resource
import sys
from prepare import CAMERAS, CONFIG, OUT, W, SRC, sha, read, write, index
from run import validate, merge, load_tensor
import torch
import numpy as np

def qwen_inventory():
    sys.path.insert(0,str(W/'qwen_turbo_ab_20261215'))
    import trial
    recipe,model,receipt=trial.config('turbo','pair01')
    info=read(receipt)
    assert info['complete'] and recipe['history_disabled'] and recipe['num_inference_steps']==8 and recipe['seed']==42
    files=info['files']
    for item in files:
        p=model/item['file']
        assert p.stat().st_size==item['bytes']
        if item['bytes']<20_000_000:
            assert sha(p)==item['verified_sha256']
    inputs=[dict(camera=r['camera'],raw=r['raw'],timestamp_s=r['timestamp_s'],
                 source_condition_sha256=r['condition']['sha256'],condition=r['condition'])
            for r in read(SRC)['rows']]
    index(inputs)
    dest=OUT/'qwen/inputs.json'
    write(dest,dict(rows=inputs,source_manifest_sha256=sha(SRC),canvas_wh=[832,480],kind='35K index only'))
    return dict(checkpoint=CONFIG['checkpoint_sha256'],source_manifest_sha256=sha(SRC),
                index_sha256=sha(dest),inputs=len(inputs),status='NEEDS_ORIGINAL_PATH_REPAIR_RECIPE',
                inherited_recipe=recipe['model_recipe'],recipe_receipt_sha256=sha(receipt),
                sizes_verified=len(files),small_hashes_verified=sum(f['bytes']<20_000_000 for f in files),
                weights_rehashed=False,reference=None,mask=None,prompt=None,
                paired_edit_only_layers=list(recipe['references']),generated_frames=0)

def main():
    assert not torch.cuda.is_available()
    torch.set_num_threads(1)
    route='recon_recam'
    plan,pre=validate(route)
    write(OUT/'qwen/inventory.json',qwen_inventory())
    hashes={}
    fixtures={}
    reports=[]
    for entry in plan['pairs']:
        pair=read(entry['path'])
        camera=entry['camera']
        x=load_tensor(pair,'source')
        assert x.shape==(1,3,121,480,832) and x.dtype==torch.float32
        assert x.min()>=-1 and x.max()<=1
        digests=[]
        for i,row in enumerate(pair['rows']):
            key=camera,row['raw']
            pixels=np.ascontiguousarray(x[0,:,i].numpy())
            digest=hashlib.sha256(pixels).hexdigest()
            assert hashes.setdefault(key,digest)==digest
            digests.append(digest)
        reports.append(dict(camera=camera,start=entry['start'],end=entry['end'],shape=list(x.shape),
                            float32_chw_sha256=hashlib.sha256(''.join(digests).encode()).hexdigest()))
        del x
        gc.collect()
        # Exercise just donor selection with 726 metadata-only stand-ins, no output PNG.
        fixtures[camera,entry['start']]=dict(frames=[
            dict(raw=r['raw'],path=f"{camera}/{entry['start']}/{r['raw']}",sha256=None,
                 rgb_sha256=None,source_condition_sha256=r['source_condition_sha256']) for r in pair['rows']])
        print('Stacked',reports[-1],flush=True)
    assert len(hashes)==597
    rows=merge(route,fixtures)['rows']
    for r in rows:
        assert r['frame_path']==f"{r['camera']}/{0 if r['raw']<=98 else 78}/{r['raw']}"
    assert len(rows)==597
    try:
        index(rows[:-1]+[rows[0]])
    except AssertionError:
        pass
    else:
        raise ValueError('Duplicate frame entered the input manifest')
    result=dict(route=route,plan_sha256=pre['plan_sha256'],check_sha256=sha(__file__),
                runner_sha256=sha(__file__.replace('check_inputs.py','run.py')),native_stacks=reports,
                overlaps_bitwise_identical=129,metadata_merge_verified=597,duplicate_rejected=True,
                gpu_calls=0,optimizer_updates=0,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    write(OUT/route/'stack.json',result)
    print('All six input stacks and donor selection passed')
if __name__=='__main__':
    main()
