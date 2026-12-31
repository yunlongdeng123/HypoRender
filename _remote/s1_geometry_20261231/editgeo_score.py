"""Pair on sensor-defined evidence only. Report equal-actor means and every denominator.
Run with drivingeditor/bin/python -IBu editgeo_score.py [--baseline] [--verify].
"""
from pathlib import Path
import argparse,json,sys
SRC=Path(__file__).resolve()
sys.path.insert(0,str(SRC.parent))
import editgeo_support as q
from editgeo_support import OUT,MASK,e,np,photo,cv2,OPS,s,BASE
HIST=e.W/BASE.name/'edits'
PIN='194d42478ecddd40bcaedca12895da0f82a5b4bcb035b374d10a3823098c78ee'
TAGS=['S10','G10','Omni40']
def load(tag,baseline):
    geo=(not baseline and tag!='Omni40')
    meta=(OUT if geo else HIST)/tag/'manifest.json'
    doc=e.read(meta)
    assert doc['status']=='PASS' and doc['plan']==s.LOCK and doc['model']==tag
    assert doc['grid']==[960,640] and tuple(doc['operations'])==OPS
    rows={s.viewkey(x):x for x in doc['rows']}
    assert len(rows)==len(doc['rows'])==210 and doc['step']==(40000 if tag=='Omni40' else 10000)
    if geo:
        assert doc['code']==e.sha(SRC.parent/'editgeo_export.py')
        assert doc['optimizer_updates']==0 and doc['previous']==e.sha(HIST/'S10/manifest.json')
        assert doc['source_manifest']==e.sha((e.W/(BASE.name if tag=='S10' else SRC.parent.name))/'F10/manifest.json')
        assert max(x['ops']['delete']['owner'] for x in rows.values())==0
        assert max(x['ops']['identity']['max_error'] for x in rows.values())<=2
    if tag!='G10':
        assert doc['checkpoint']==e.read(HIST/tag/'manifest.json')['checkpoint']
    return dict(rows=rows,meta=e.sha(meta),checkpoint=doc['checkpoint'],geo=geo)

def read_sample(tag,data,k):
    rec=data['rows'][k]
    rel=Path(k[0])/('%03d_%s'%k[1:])
    rgb={};geo={}
    for op in OPS:
        img=(OUT if tag=='G10' else HIST)/tag/rel/(op+'.png')
        pin=rec['ops'][op]['png'] if data['geo'] else rec['sha256'][op]
        rgb[op]=e.image(img,pin)[::2,::2].reshape(-1,3).astype('i2')
        if data['geo']:
            file=OUT/tag/rel/(op+'.bin')
            b=file.read_bytes()
            assert e.digest(b)==rec['ops'][op]['bin']
            arr=np.frombuffer(b,'<f2').reshape(4,-1).astype('f')
            assert arr.shape==(4,320*480) and np.isfinite(arr).all()
            assert np.max(arr[0]+arr[1]-arr[2])<.002
            if op=='delete':assert not arr[0].any()
            geo[op]=arr
    return rgb,geo
def diff(A,B):
    return np.abs(A-B).mean(axis=1)
def metrics(rgb,geo,m):
    result={}
    def add(k,x,percent=False):
        if len(x)<8:return
        result[k]=dict(n=len(x),value=float(x.mean(dtype=float))*(100 if percent else 1))
    ind=m['core'];raw=rgb['identity'];deleted=rgb['delete']
    add('delete_unchanged_pct',diff(raw[ind],deleted[ind])<=2,True)
    points=m['reveal'];color=m['ref_rgb'].astype('i2')
    add('reference_identity_mae',diff(raw[points],color))
    add('reference_delete_mae',diff(deleted[points],color))
    if geo:
        own,st,alpha,z=geo['delete']
        add('identity_owner_pct',geo['identity'][0,ind]>=.5,True)
        add('delete_transparent_pct',alpha[ind]<.5,True)
        add('delete_environment_pct',1.-alpha[ind],True)
        add('delete_in_volume_pct',(alpha[ind]>=.5)&(z[ind]>m['core_near']+.10)&(z[ind]<m['core_far']-.10),True)
        add('delete_static_in_volume_pct',(st[ind]>=.5)&(z[ind]>m['core_near']+.10)&(z[ind]<m['core_far']-.10),True)
        add('reference_static_pct',st[points]>=.5,True)
        add('reference_z_match_pct',(st[points]>=.5)&(np.abs(z[points]-m['ref_z'])<=.5+.01*m['ref_z']),True)
        add('reference_too_near_pct',(alpha[points]>=.5)&(z[points]<m['ref_z']-.5-.01*m['ref_z']),True)
    for op in OPS[2:]:
        img=rgb[op];key=op+'_'
        old=m[key+'old'];dest=m[key+'arrive'];front=m[key+'blocked'];revealed=m[key+'reveal']
        add(key+'old_mae_vs_delete',diff(img[old],deleted[old]))
        add(key+'old_changed_pct',diff(img[old],deleted[old])>=10,True)
        add(key+'foreground_changed_pct',diff(img[front],deleted[front])>=10,True)
        add(key+'arrive_changed_pct',diff(img[dest],deleted[dest])>=10,True)
        if len(revealed):
            where=np.searchsorted(points,revealed)
            assert np.array_equal(points[where],revealed)
            add(key+'reference_mae',diff(img[revealed],color[where]))
        if geo:
            own,st,alpha,z=geo[op]
            add(key+'old_owner_pct',own[old]>=.5,True)
            add(key+'old_transparent_pct',alpha[old]<.5,True)
            add(key+'foreground_overwritten_pct',own[front]>=.5,True)
            add(key+'foreground_owner_mass_pct',own[front],True)
            for sub in ('arrive','unknown','known'):
                px=m[key+sub]
                add(key+sub+'_owner_pct',own[px]>=.5,True)
            add(key+'arrive_valid_pct',(own[dest]>=.5)&(np.abs(z[dest]-m[key+'z'])<=.5+.01*m[key+'z']),True)
    return result

def summarize(rows):
    names=sorted(set(k for row in rows for model in row['models'].values() for k in model))
    out={}
    for name in names:
        by={};views=[]
        tags=sorted({k for r in rows for k,model in r['models'].items() if name in model})
        for r in rows:
            values=[r['models'][t].get(name) for t in tags]
            if all(value is None for value in values):continue
            assert all(value is not None for value in values)
            assert len(set(value['n'] for value in values))==1
            pair=np.array([v['value'] for v in values])
            views.append(dict(view=s.viewkey(r),n=values[0]['n'],scores=dict(zip(tags,pair.tolist()))))
            by.setdefault(r['actor'],[]).append(pair)
        assert views and by
        means={actor:np.mean(samples,0) for actor,samples in by.items()}
        avg=np.mean(list(means.values()),0)
        lead='G10' if 'G10' in tags else 'S10'
        better_high=name.endswith(('owner_pct','valid_pct','z_match_pct','static_pct')) and not name.endswith('old_owner_pct')
        out[name]=dict(actors=len(means),views=len(views),pixels=sum(x['n'] for x in views),
             equal_actors=dict(zip(tags,avg.tolist())),
             by_actor={a:dict(views=len(by[a]),scores=dict(zip(tags,v.tolist()))) for a,v in means.items()},
             examples=sorted(views,key=lambda x:x['scores'][lead],reverse=not better_high)[:3])
    return out

def test():
    # Empty support never contributes. Directly measure a known ghost and
    # a correct occluder in the metric implementation.
    px=np.arange(12);ones=np.ones(12,dtype='f')
    mask=dict(core=px,core_near=ones,core_far=ones*4,reveal=px,ref_z=ones*6,ref_rgb=np.zeros((12,3),'u1'))
    for op in OPS[2:]:
        for sub in ['arrive','reveal','known','old','blocked']:mask[op+'_'+sub]=px
        mask[op+'_unknown']=px[:0];mask[op+'_z']=ones*6
    imgs={op:np.zeros((12,3),'i2') for op in OPS}
    imgs['identity'][:]=100
    maps={op:np.stack((ones*0,ones,ones,ones*6)) for op in OPS}
    maps['left'][0]=1.;maps['left'][1]=0.
    vals=metrics(imgs,maps,mask)
    assert vals['left_old_owner_pct']['value']==100 and vals['right_foreground_overwritten_pct']['value']==0
    assert vals['reference_z_match_pct']['value']==100 and 'left_unknown_owner_pct' not in vals

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--baseline',action='store_true')
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    test()
    assert e.sha(MASK/'manifest.json')==PIN
    freeze=e.read(MASK/'manifest.json')
    assert freeze['script']==e.sha(q.SRC) and freeze['plan']==s.LOCK
    setup=s.load_setup()
    expected={(req['actor'],key['raw'],key['camera']):req for req in setup['plan']['requests'] for key in req['keys']}
    methods={tag:load(tag,a.baseline) for tag in TAGS if tag!='G10' or not a.baseline}
    for meta in methods.values():
        assert set(meta['rows'])==set(expected) and all(v['track']==expected[k]['track'] for k,v in meta['rows'].items())
    rows=[]
    for r in freeze['rows']:
        k=s.viewkey(r);file=MASK/r['file']
        assert e.sha(file)==r['sha256']
        with np.load(file,allow_pickle=False) as z:
            masks={name:z[name] for name in z.files}
        row=dict(actor=k[0],raw=k[1],camera=k[2],models={})
        for tag,meta in methods.items():
            rgb,geo=read_sample(tag,meta,k)
            row['models'][tag]=metrics(rgb,geo,masks)
        rows.append(row)
        if len(rows)%10==0:print('SCORED',len(rows),photo.resources(),flush=True)
    assert len(rows)==83
    mode='baseline' if a.baseline else 'paired'
    def store(name,obj):
        return q.save(OUT/(mode+name+'.json'),(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode(),a.verify)
    content=dict(status='EDIT_GEOMETRY_'+mode.upper(),models=list(methods),script=e.sha(SRC),support=PIN,
       sample_counts=freeze['samples'],sweep_conflicts=freeze['sweep_conflicts'],rows=store('_rows',rows),
       inputs={t:dict(manifest=m['meta'],checkpoint=m['checkpoint']) for t,m in methods.items()},
       definitions=[
           'Frozen 14 actors x 5 times x 3 cameras. 83 observed actor-views at >=128 source pixels and >=8 core pixels. Minimum 8 samples per region. Average within each vehicle, then across represented vehicles equally.',
           'Unedited source uses 5x5 erosion intersecting the observed 3D box. Transparent = total alpha <0.5. In-volume = composite expected z inside the previous box by >0.10 m, alpha or static weight >=0.5. This is a risk proxy, not a count of Gaussians or a direct test for residual appearance.',
           'References use nearest static returns in >=2 distinct other times, agreement in z and unobstructed rays, RGB range <=32/channel. Time-varying shadows and unobserved geometry are not scored as ground truth.',
           'Newly occupied points use translated target LiDAR surfaces from source core, a deeper local hit, a clear ray to the predicted depth and a one-pixel gap to the old support. Unknown source-image labels at the destination are reported separately. Known includes other annotated objects behind the translation.',
           'Protected foreground is measured ahead of the entire translated volume by >0.35 m outside source halo. Overwritten means translated optical weight >=0.5. Arrive valid means target weight >=0.5 and composite optical z within (0.5 m + 1%) of the translated hit.',
           'Vacated source is original core outside the shifted hull and two-pixel halo. Compare with deletion at fixed camera. RGB changed means MAE >=10 of 255, unchanged <=2. RGB amplitudes are not geometry quality rankings. Omni40 has no comparable layer export.',
           'Sweep uses continuous translations at fixed orientation against other frame annotations only. No certificate about unobserved matter. Timing for eligibility uses the same central exposure pose across all methods.'],
       metrics=summarize(rows))
    print('PASS',mode,store('',content),flush=True)
    for name,m in content['metrics'].items():
        print(name,m['actors'],m['views'],m['pixels'],m['equal_actors'])
if __name__=='__main__':main()
