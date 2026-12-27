"""Cross-check the paired D15 and H15 train logs, geometric denominators and reference images."""
from launch import *
from PIL import Image
import numpy as np
import cv2
REC=A/'records'
SUB=REC/'H15'
def run():
    ctrl=read(SCALE/'15k/job/complete.json')
    trial=read(G/'15k/job/complete.json')
    gate=read(G/'engineering/passed.json')
    assert gate['sources']==files()==read(REC/'preflight.json')['sources']
    assert gate['primary']['cuda_s']>=600 and gate['max_loss_difference']<=.002
    assert gate['initial']==PIN==trial['parent_sha256']==ctrl['parent_sha256']
    assert trial['smoke_sha']==sha(G/'engineering/passed.json') and gate['replay']['updates']==11
    assert trial['sha256']==read(REC/'archive.json')['archives']['15k']['checkpoint']['sha256']
    assert trial['draws']==ctrl['draws'] and ctrl['sha256']==REFERENCE
    assert trial['updates']==ctrl['updates']==5000
    old,new=[p/'15k/job/formal_SH' for p in (SCALE,G)]
    for folder,receipt in [(old,ctrl),(new,trial)]:
        assert sha(folder/'steps.jsonl')==receipt['log']
        assert read(folder/'roundtrip.json')['step']==10000
    t,r=rows(new),rows(old)
    assert trace(t)==trace(r) and len(t)==5000 and len(set(v['observation_id'] for v in t))==480
    for x,y in zip(t,r):
        assert x['raw']%5!=4 and x['stats']['rgb_width']==960
        for key in ['median_target','surface_target','road_added_pixels']:
            assert x['stats'].get(key)==y['stats'].get(key)
    assert trial['active']==1124 and trial['active']==ctrl['active']
    cameras={}
    for c in CAMS:
        u=[v for v in t if v['camera_name']==c]
        cameras[c]=dict(updates=len(u),raw=len(set(v['raw'] for v in u)),
             grad_steps={k:sum(x['stats'][k]>0 for x in u) for k in ['screen_static_hr','screen_dynamic_hr','screen_static_lr']},
             road=sum(x['stats'].get('road_added_pixels',0) for x in u),
             fine=sum(x['stats'].get('road_rgb_subpixels',0) for x in u),
             surface=sum(x['stats'].get('surface_target',0) for x in u))
    reducer=mod('frozen_reduce',A.parent/SCALE.name/'summarize_run.py').reduce
    obs={}
    for group,folder in [('D15',old),('H15',new)]:
        obs[group]=sorted([reducer(f) for f in (folder/'reset').glob('*.json')],key=lambda r:(r['step'],['before','after','end','restore'].index(r['stage'])))
        steps=obs[group]
        assert [v['step'] for v in steps if v['stage'] in ['before','after']]==[12000,12000]
        assert steps[-1]['step']==15000
        for tag,v in read(SUB/'road.json')['groups'].items():
            for key in ['accurate','covered']:
                assert steps[-1][tag][key]==v['by_method']['15k' if group=='D15' else 'H15'][key]
    photo=read(A/'photometry/visual_H15.json')
    assert photo['source']==sha(A/'photometry/run.py')
    save(SUB/'visual.json',photo)
    high=read(REC/'hires_color.json')
    assert high['checkpoints']==[REFERENCE,trial['sha256']] and len(high['views'])==117
    for k,cnt in cameras.items():assert cnt['raw']==160
    summary=dict(gate=gate,control=ctrl,trial=trial,steps_paired=5000,cameras=cameras,events=obs,code=sha(__file__),
        training_intervention='Native RGB streams only. Same 480 geometry, edit and shadow paths. Doubled camera focal, principal point, width and height. No F, no distillation.')
    save(SUB/'training.json',summary)
    print(cameras)
def figures():
    from native_eval import cap,gt_for
    import torch
    torch.set_num_threads(1)
    proof=read(SUB/'geometry.json')
    assert proof['status']=='PASS' and not proof['self_test_only']
    for k,h in proof['records'].items():assert sha(SUB/(k+'.json'))==h,k
    dst=G/'figures/H15'
    v=cap.views()
    allmeta=read(REC/'hires_color.json')['views']
    # Prespecified held views, selected without consulting the sign of any metric.
    for i,j in [(49,1),(79,2),(79,3),(94,1),(119,3),(194,3)]:
        c=CAMS[j-1]
        row=v[i,c]
        meta=next(m for m in allmeta if (m['raw'],m['camera'])==(i,c))
        gt,valid=gt_for(row)
        cols=[gt]
        for name in ('D15','H15'):
            p=G/'hires'/name/'corrected'/f'{i:03}_{c}.png'
            assert sha(p)==meta['hashes'][name]
            cols.append(cv2.imread(str(p),1)[:,:,::-1])
        img=np.hstack(cols)
        f=dst/f'native{i:03}_{j}.png'
        if not f.exists():Image.fromarray(img).save(f)
        assert np.array_equal(img,np.asarray(Image.open(f)))
    items=[]
    for f in sorted(dst.glob('*.png')):
        with Image.open(f) as im:
            assert im.mode=='RGB' and im.size==((2880,640) if f.name.startswith('native') else (1440,1280))
            im.verify()
        got=sha(f)
        if not f.name.startswith('native'):assert proof['figures'][f.name]==got
        items.append(dict(file=f.name,bytes=f.stat().st_size,sha256=got))
    assert len(items)==14
    save(SUB/'figures.json',items)
    print('verified',len(items),sum(k['bytes'] for k in items))
if __name__=='__main__':
    run()
    figures()

