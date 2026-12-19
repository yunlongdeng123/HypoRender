"""Independent CPU audit of the four GPU probes, and matched 17-step cleanup."""
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
from PIL import Image

H=Path(__file__).resolve().parent
W=H.parents[1]
DATA=W/'hugsim_alignment_20261206/data'
MODEL='1430ef8bcf1d4791980d3bb15fb8a1225addb8e0a83f9dce46dfb36cecdebc33'
CAMS=('front_left','front','front_right')
MEDIA=W/'S1_front3_vehicle_box_only_20261210/extension40/media/step_035000'

def read(p):
    return json.loads(p.read_bytes())

def image(v):
    path=Path(v['path'])
    assert sha256(path.read_bytes()).hexdigest()==v['sha256']
    with Image.open(path) as im:
        assert im.mode=='RGB' and im.size==(480,320)
        a=np.asarray(im)
    assert sha256(a.tobytes()).hexdigest()==v['rgb_sha256']
    return a

def rot(yaw):
    c,s=np.cos(yaw),np.sin(yaw)
    return np.array([[c,-s],[s,c]])

def clipped(T,K,box,offset,edit):
    center=np.array(box['xyz'])+offset
    yaw=box['yaw']
    if edit is not None:
        center[:2]=edit[:2]
        yaw=edit[2]
    p=np.array(list(product([-.5,.5],repeat=3)))*box['dimensions']
    p[:,:2]=p[:,:2]@rot(yaw).T
    cam=(p+center-T[:3,3])@T[:3,:3]
    q=cam[cam[:,2]>.02]@K.T
    if not len(q):
        return None
    uv=q[:,:2]/q[:,2:]
    lo=np.maximum([0.,0.],uv.min(0))
    hi=np.minimum([480.,320.],uv.max(0)+1)
    if (lo>=hi).any():
        return None
    return np.r_[lo,hi].round(2).tolist()

def four():
    frames=json.loads(gzip.decompress((DATA/'physics/map_tracks.json.gz').read_bytes()))['frames']
    views={(r['raw'],r['camera']):r for r in read(DATA/'geometry/views.json')}
    aliases=read(W/'scene065_edit_20261213/metric/candidates.json')['aliases']
    requests=read(H.parent/'frames.json')
    answers=list(map(json.loads,(H/'responses.jsonl').read_text().splitlines()))
    assert len(answers)==12
    res=[]
    for j,req in enumerate(requests):
        i=req['raw']
        edited,base,repeated=answers[j],answers[4+j],answers[8+j]
        for r in (edited,base,repeated):
            assert r['ok'] and r['raw']==i and r['checkpoint']==MODEL and set(r['views'])==set(CAMS)
            assert r['timestamp_us']==frames[i]['timestamp_us']
            receipt=Path(r['views']['front']['path']).parent/'sensor.json'
            assert sha256(receipt.read_bytes()).hexdigest()==r['receipt_sha256']
            assert read(receipt)=={k:v for k,v in r.items() if k not in ('receipt_sha256','seconds','peak_bytes')}
        assert edited['receipt_sha256']==repeated['receipt_sha256'] and edited['actors']==req['actors']
        assert not base['actors']
        row=frames[i]
        offset=np.array(row['map_offset'])
        E=np.array(row['ego'])
        reference=(E@[1.458,0,.9,1])[:2]+offset[:2]
        goal=np.array(req['actors']['ego'])
        transform=rot(goal[2])@rot(np.arctan2(E[1,0],E[0,0])).T
        boxes={b['track_id']:b for b in row['boxes']}
        gold=np.asarray(Image.open(MEDIA/('raw%03d.png'%i)).convert('RGB'))
        results={}
        camera_error=0.
        for k,cam in enumerate(CAMS):
            source=views[i,'CAM_'+cam.upper()]
            B=np.array(source['T_source_world_from_camera'])
            B[:3,3]+=offset
            T=B.copy()
            T[:2,:3]=transform@B[:2,:3]
            T[:2,3]=goal[:2]+transform@(B[:2,3]-reference)
            K=np.array(source['K'])
            K[:2,2]-=.5
            obj={}
            for label,record,target in (('native',base,B),('cut',edited,T)):
                v=record['views'][cam]
                assert np.array_equal(K,np.asarray(v['K']))
                camera_error=max(camera_error,float(abs(target-v['T_map_camera']).max()))
                assert abs(v['exposure_s']-source['timestamp_s'])<1e-8
                rgb=image(v)
                if label=='native':
                    assert np.array_equal(rgb,gold[:,480*k:480*(k+1)])
                for a in ('a17','a3'):
                    rect=clipped(target,K,boxes[aliases[a]],offset,record['actors'].get(a))
                    if rect is not None or v['owner_px'][a]:
                        obj.setdefault(a,{})[label]=dict(owner_px=v['owner_px'][a],
                            owner_box=v['owner_boxes'][a],projected_log_time_box=rect)
            if obj:
                results[cam]=obj
        assert camera_error<1e-8
        res.append(dict(raw=i,views=results,edited=edited['edited'],camera_error=camera_error,
                        receipt=edited['receipt_sha256'],replay_match=True))
    return dict(gold_rgb_equal=12,repeat_rgb_equal=12,frames=res,checkpoint=MODEL,
                max_model_camera_error=max(r['camera_error'] for r in answers),
                gpu_peak_bytes=max(r['peak_bytes'] for r in answers),
                pose_note='Boxes use log frame timing. The Gaussian bank uses each camera exposure.')

def cleanup():
    answers=list(map(json.loads,(H/'clean_results.jsonl').read_text().splitlines()))
    assert len(answers)==21
    clips=[]
    protected=paint=0
    for j,r in enumerate(answers):
        i=r['raw']
        assert r['ok'] and r['checkpoint']==MODEL and not r['diffusion']
        assert r['renderer']=='native_35k_gpu_causal_ground_color'
        original=('probe/first' if j<4 else 'work/clip1')
        p=H.parent/original/('raw%03d'%i)/'sensor.json'
        old=read(p)
        assert old['actors']==r['actors']
        out=Path(r['views']['front']['path']).parent
        assert sha256((out/'sensor.json').read_bytes()).hexdigest()==r['receipt_sha256']
        assert sha256((out/'native/sensor.json').read_bytes()).hexdigest()==r['native_receipt_sha256']
        if r['road_atlas']:
            assert r['road_atlas']['history']==[0,i-1]
        obs={}
        for cam in CAMS:
            v=r['views'][cam]
            a=old['views'][cam]
            assert v['native_sha256']==a['sha256']
            assert sha256((out/'native'/(cam+'.png')).read_bytes()).hexdigest()==a['sha256']
            assert all(v[k]==a[k] for k in ('K','T_map_camera','depth_sha256','owner_sha256','shadow_sha256','owner_px','owner_boxes'))
            rgb0=image(a)
            rgb1=image(v)
            if j<4:
                with Image.open(H/'clean2'/('raw%03d'%i)/(cam+'.png')) as prior:
                    assert np.array_equal(rgb1,np.asarray(prior))
            err=abs(rgb1.astype('i')-rgb0.astype('i')).max(axis=2)
            audit=v['repair']
            assert (err>0).sum()==audit['changed_px']
            if audit['changed_px']:
                obs[cam]=dict(changed_px=audit['changed_px'],core_px=audit['static_core_px'],
                              processed_px=audit['core_processed_px'],direct_support_px=audit['direct_support_px'],
                              core_native=audit.get('native'),core_clean=audit.get('clean'),
                              max_delta=int(err.max()),mean_max_delta=round(float(err.mean()),4))
            protected+=audit['changed_protected_px']
            paint+=audit.get('changed_visible_paint_px',0)
        clips.append(dict(raw=i,changes=obs,history=r['road_atlas'],receipt=r['receipt_sha256']))
    assert [r['raw'] for r in clips[4:]]==list(range(20,37))
    assert paint==protected==0
    pairs={}
    for i in (28,35):
        first=[r for r in answers if r['raw']==i]
        assert len(first)==2
        assert all(first[0]['views'][c]['rgb_sha256']==first[1]['views'][c]['rgb_sha256'] for c in CAMS)
        pairs[i]=True
    return dict(branch='causal_ground_color',sources=answers[0]['cleanup_sources'],checks='engineering only',
                four=clips[:4],clip=clips[4:],independent_native_png_equal=63,
                clip_rgb_equal_to_first_probes=pairs,changed_protected_px=protected,
                changed_visible_map_paint_seed_px=paint,peak_bytes=max(a['peak_bytes'] for a in answers),
                clip_median_seconds=round(float(np.median([a['seconds'] for a in answers[4:]])),3))

if __name__=='__main__':
    result=dict(native=four(),clean=cleanup())
    (H/'four.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
    print('checked native and optional cleaner')
