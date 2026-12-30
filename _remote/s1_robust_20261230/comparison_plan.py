"""Freeze common track, time, geometry and reference crops before paired edit rendering."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cross_view import *
import trajectory as tr
def write(name,d):
    data=json.dumps(d,indent=1,ensure_ascii=False,allow_nan=False,sort_keys=True)+'\n'
    path=HERE/name
    if path.exists():assert path.read_text()==data
    else:path.write_text(data)
def plan():
    common=e.read(HERE/'common.json')
    mapping=common['mapping']
    assert mapping['common']==[f'a{a}' for a in COMMON]
    table={n['actor']:n for n in mapping['roster'] if n['actor']}
    roster=e.read(tr.R/'evidence/actor_roster.json')
    frames=e.read(tr.FRAME)
    expected=e.read(s.N/'delete_plan.json')
    assert expected['mask']==common['mask_manifest']==s.MASKS
    coverage=e.read(s.MASK/'coverage.json')
    assert e.sha(s.MASK/'coverage.json')==e.read(BASE/'mask_quality.json')['bindings']['coverage.json']
    requests=[]
    for anchor in expected['items']:
        a=anchor['actor'];code=a+1;tag=f'a{a}'
        if a not in COMMON:continue
        m=table[tag];uuid=m['track']
        assert uuid==roster[str(code)] and anchor['code']==code
        i=anchor['raw'];E=np.array(frames[i]['T_world_from_ego'])
        get=lambda t:next((o for o in frames[t]['objects'] if o['track_id']==uuid),None)
        obj=get(i);angle=obj['heading_vehicle']
        left=E[:3,:3]@[-np.sin(angle),np.cos(angle),0.]
        left[2]=0;left=left/np.linalg.norm(left)
        # Stress test only. Same world vector for every camera and time within one clip.
        d=left*0.75
        t0=max(0,min(i-2,len(frames)-5))
        keys=[]
        for t in range(t0,t0+5):
            if get(t) is None:continue
            for k,c in enumerate(e.CAMS):
                n=coverage[f'{t:03}_{k}.npz']['physical']['positive'][e.read(tr.R/'config_C.json')['dynamic_actor_ids'].index(code)]
                keys.append(dict(raw=t,camera=c,mask_480=n))
        assert any(k['raw']==i and k['camera']==anchor['camera'] and k['mask_480']==anchor['pixel_count'] for k in keys)
        requests.append(dict(actor=tag,track=uuid,ours_owner=code,omni_rigid_node=m['model'],omni_dataset_id=m['raw_id'],
            anchor=anchor,offsets_world_m={'left':d.tolist(),'right':(-d).tolist()},keys=keys))
    assert len(requests)==14
    out=dict(schema='paired_edit_065.v1',created_after_reconstruction=True,execution_status='PENDING_PAIRED_RENDER',
        selection='Common UUID only. Fixed largest physical eroded core per vehicle. Up to five labeled timestamps including anchor. Three physical cameras. Retain all views even when source vehicle leaves view.',
        reconstruction=dict(images=597,timestamps=199,holdout=0,eligible_observations=2079,
          compare_equal_steps=False,ours_step=10000,omni_step=40000,reference=e.sha(HERE/'common.json')),
        operations=['identity','delete','left','right'],grid=[960,640],axes='Waymo world, z up, left at anchor from annotated heading. Preserve original rotation. No scene-specific offsets.',
        collision_policy='Mark geometric collisions, off-road or off-screen positions separately using shared original geometry before scoring. Pure stress tests do not count as valid traffic cases. Report missing and unsupported cases per model.',
        support='Freeze before rendering. Independent, time-aligned visibility for newly revealed static surfaces. Exclude unobserved pixels from photometric truth, count all exclusions. Identical crop and support for both models.',
        scores={'identity':['body LPIPS','core LPIPS','context LPIPS','outside PSNR','gray rate','registration'],
            'delete':['old silhouette residual','revealed static depth/colour on repeated observations','unsupported fraction','unchanged-region drift'],
            'move':['projected displacement error','source ghost rate','other identity leakage','visible surface reprojection','temporal flicker'],
            'shadow':['road contact','old shadow persistence','light direction','outside-receiver drift','blinded paired review']},
        bindings={'ours':e.read(s.N/'F10/manifest.json')['checkpoint'],'omni':mapping['checkpoint'],'views':e.sha(tr.R/'views.json'),
                  'masks':s.MASKS,'anchors':e.sha(s.N/'delete_plan.json'),'frames':e.sha(tr.FRAME),'script':e.sha(Path(__file__))},
        requests=requests)
    out['actor_views']=sum(len(r['keys']) for r in requests)
    out['planned_per_model']=out['actor_views']*len(out['operations'])
    write('edit_plan.json',out)
    print(out['actor_views'],out['planned_per_model'])
def evidence():
    scene,src=sources()
    picks=[(3,79,0),(3,79,2),(11,45,0),(11,45,1),(7,154,0),(10,119,1),(19,184,1)]
    # Native small crops, all three methods in the same region. No enhancement.
    cases=[]
    for actor,i,c in picks:
        k=(i,e.CAMS[c])
        rec,=[r for r,_,_,_ in s.regions(scene,k) if r['actor']==f'a{actor}']
        x,y,u,v=rec['xyxy']
        w,h=max(240,u-x),max(160,v-y)
        l=np.clip((x+u-w)//2,0,960-w);t=np.clip((y+v-h)//2,0,640-h)
        ims=frame(scene,src,k)
        crop=np.concatenate([ims[n][t:t+h,l:l+w] for n in ['real','I10','Omni40']],axis=1)
        path=Q/f'v{actor}_{i}_{c}.webp'
        Image.fromarray(crop).save(path,lossless=True,method=5)
        assert np.array_equal(np.array(Image.open(path)),crop)
        cases.append(dict(actor=actor,raw=i,camera=c,xywh=list(map(int,[l,t,w,h])),file=path.name,sha=e.sha(path)))
    write('illustrations.json',dict(columns=['real','I10','Omni40'],posthoc=True,rows=cases))
    print('crops',len(cases))
if __name__=='__main__':plan();evidence()
