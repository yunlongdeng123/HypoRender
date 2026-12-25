"""Collect receipts only on SSD. No model, image sequence or raw arrays in the repository."""
from isolate import *
import numpy as np
root=D/'road';teacher=D/'vc01';rec=A/'records'
def copy(src,name):
    assert src.stat().st_size<1200000
    shutil.copyfile(src,rec/name)
    assert sha(src)==sha(rec/name)
    return read(src)
def main():
    result=copy(root/'result.json','result.json')
    grad=copy(teacher/'gradient.json','gradient.json')
    pr=copy(teacher/'preview.json','preview.json')
    vc=copy(teacher/'output/receipt.json','teacher.json')
    ar=copy(D/'teacher_env/model.manifest.json','teacher_cloud.json')
    copy(D/'query_tests/cpu_test.json','query_test.json')
    assert grad['preview_sha256']==sha(rec/'preview.json')
    assert ar['sha256']==vc['checkpoint_sha256'] and sum(x['size'] for x in ar['parts'])==ar['size']
    assert pr['inference_sha256']==sha(rec/'teacher.json') and pr['query_sha256']==sha(root/'query/manifest.json')
    assert result['run']['sha256']==grad['checkpoint']==pr['cache']['student_sha256']
    assert grad['optimizer_updates']==0 and pr['preview_only'] and pr['cache']['dry_run'] and grad['count']==pr['rows'][8]['kept']
    assert not (teacher/'cache/training').exists() and vc['ddim_steps']==50 and vc['gpu_forward']
    job=root/'job'
    from four import viewsets,m
    prep,logs=viewsets()
    poses={}
    for tag,log in zip(['road','visibility'],logs):
        u=log['views']
        assert len(u)==17 and all(x['other_masks_match'] and x['shadow_only_geometry_equal'] and x['delete_a3_max']==0 for x in u.values())
        poses[tag]={k:dict(mean=float(np.mean([v[k] for v in u.values()])),max=max(x[k] for x in u.values())) for k in ('pose_residual_m','pose_residual_deg')}
        poses[tag]['rows']={k:{i:v[i] for i in ('pose_residual_m','pose_residual_deg','active','delete_a3_max')} for k,v in u.items()}
    save(rec/'poses.json',poses)
    checksums=read(rec/'four.json')['checkpoints']
    assert checksums==read(rec/'support_pair.json')['checkpoints']
    assert checksums==[read(rec/'training.json')[k] for k in ['base','trial']]
    assert checksums==[read(rec/'continuation.json')['variants'][k]['sha256'] for k in ['road','visibility']]
    assert len(read(rec/'figures.json'))==6
    assert read(rec/'pair.json')['views']==117 and not read(rec/'pair.json')['self_comparison']
    print('verified',checksums)
if __name__=='__main__':main()
