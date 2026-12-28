"""Score the 13 historical road views and the 890 paired returns on CPU.
  python -Bu eval/road.py check
  python -Bu eval/road.py 20000 [--input /.../eval/20000] [--out result.json]
The check mode compares H15 with a second reading of H15, not a trained stage.
"""
import sys,os,argparse,json,hashlib
from pathlib import Path
sys.dont_write_bytecode=True
os.environ['CUDA_VISIBLE_DEVICES']=''
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
HERE=Path(__file__).resolve().parent
REMOTE=HERE.parents[1]
PREV=REMOTE/'s1_nearfield_20261227'/'control'
REG=REMOTE/'s1_registration_20261227'/'road'/'road_960.json'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert __debug__ and sha(PREV/'road_check.py')=='a7030134204f0880d52fc99a783d5904fbfe11de6021aef4a3756a09432241c4'
assert sha(REG)=='e05c4341e6b9a9cd34b5c9d20f144ecd8f70030d625e0c5351ca0b8ebfb4c997'
sys.path.insert(0,str(PREV))
import road_check as legacy
import cv2,numpy as np
cv2.setNumThreads(1)
ds=legacy.ds
read=ds.data
ROOT=ds.W/HERE.parent.name/'eval'
H15=ds.G/'hires'/'H15'
ARCHIVE=legacy.DEPTH
CHANGES=read(REG)['changes']
assert len(CHANGES)==27 and sha(H15/'manifest.json')==ARCHIVE['checkpoints']['H15']['manifest']
assert not os.environ['CUDA_VISIBLE_DEVICES'] and len(os.sched_getaffinity(0))==1
CAM={1:'front',3:'right'}
GROUPS={'front':4434,'right':5133,'late':12163}
CONVENTIONS={'primary':'native','sensitivity':'raster'}
FIELDS={k for x in ds.LAYERS.values() for k in x}
def stem(i,k):return f'{i:03}_{ds.CAM[k]}'
def group(i,k):return 'late' if i in ds.LATE else CAM[k]
def bind(folder,tag):
    p=folder/'manifest.json'
    r=read(p)
    assert r['status']=='PASS' and r['step']==int(tag) and r['tag']==tag
    assert r['source']==sha(HERE/'capture.py') and r['resolution']==[960,640]
    assert r['calibration_checkpoint']==legacy.ID and r['optimizer_updates']==0
    assert r['views']==len(r['files'])==117 and r['held']==list(range(4,199,5))
    assert set(r['depth'])=={stem(i,k)+'.npz' for i,k in ds.PAIRS}
    assert len(r['road_terms'])+len(r['road_absent'])==54
    assert r['checkpoint']!=legacy.ID and len(r['checkpoint'])==64
    return r,sha(p)
def maps(root,i,k,rec):
    key=stem(i,k)
    name=key+'.npz'
    p=root/'depth'/name
    entry=read(p.with_suffix('.json'))
    file_id=ARCHIVE['files']['H15/'+key] if rec is None else rec['depth'][name]
    assert sha(p)==entry['sha256']==file_id
    assert entry['camera']==ds.CAM[k] and entry['stem']==key and entry['shape']==[640,960]
    assert entry['delete_a3_max']==0 and entry['step']==(15000 if rec is None else rec['step'])
    assert abs(entry['time']-ds.V[i,ds.CAM[k]]['model_timestamp'])<1.e-6
    if rec is not None:
        q=rec['files'][key+'.png']
        assert q['raw']==i and q['camera']==ds.CAM[k] and entry['time']==q['model_timestamp']
    with np.load(p,allow_pickle=False) as f:
        data={name:f[name] for name in FIELDS}
        if rec is not None:
            rgb=f['delete_rgb']
            assert rgb.shape==(640,960,3) and rgb.dtype==np.uint8
    for name,a in data.items():
        assert a.shape==(640,960) and np.isfinite(a).all()
        if 'alpha' in name:assert a.min()>=-.0001 and a.max()<=1.0001
    return data
def masks(i,k,obs):
    valid,ref,_,_=obs[i,k]
    key=f'{i:03}_{k}'
    p=ds.H/'pre'/(key+'.npz')
    assert sha(p)==ds.PRE['views'][key]['sha']
    with np.load(p,allow_pickle=False) as u:
        vehicle=(u['o']==4)&np.isin(u['sem'],range(13,19))&u['valid']
    core=cv2.erode(vehicle.astype('B'),np.ones((5,5),'B'))>0
    pc=valid&core
    old=legacy.expected[i,group(i,k)]
    assert hashlib.sha256(pc.tobytes()).hexdigest()==old['pc_sha256']
    assert np.all((ref[pc]>1)&(ref[pc]<65))
    return core,pc,ref[pc]
def cells(data,key,mask):
    return np.stack([d[key].reshape(320,2,480,2).transpose(0,2,1,3)[mask].reshape(-1,4) for d in data]).astype('d')
def reveal(i,k,data,obs):
    name=group(i,k)
    core,pc,ref=masks(i,k,obs)
    a=cells(data,'delete_alpha',pc)
    z=cells(data,'delete_z',pc)
    full=cells(data,'delete_alpha',core)
    part=(a,z,ref,full)
    row=legacy.compare(*part)
    row.update(raw=i,group=name,camera=ds.CAM[k],core_integrity=legacy.diagnostic(full,core))
    prior=legacy.expected[i,name]['native960']
    assert row['core']==prior['core'] and row['supported']==prior['supported']
    # Intersection MAE depends on which *other* checkpoint is covered.
    for key,item in row['by_method']['H15'].items():
        if key!='joint_mae_m':
            assert item==prior['by_method']['H15'][key],(i,name,key)
    return part,row
def aggregate(rows,blocks,methods):
    result={}
    for group,n in GROUPS.items():
        r=legacy.collect(blocks[group])
        assert r['supported']==n
        cohort=[x['core_integrity'] for x in rows if x['group']==group]
        r.update(largest={m:max(x['by_method'][m]['largest'] for x in cohort) for m in methods},
                 new_weak_core=sum(x['new_weak'] for x in cohort),restored_core=sum(x['restored'] for x in cohort))
        assert r['by_method'][methods[1]]['weak']-r['by_method'][methods[0]]['weak']==r['new_weak_core']-r['restored_core']
        result[group]=r
    return dict(summary=result,by_raw=rows)
def measure(views,methods,test):
    result={}
    for domain,layers in views.items():
        result[domain]={}
        for layer,records in layers.items():
            score=ds.summarize(records,domain=='primary')
            old=ARCHIVE[domain][layer]
            for name,item in score['groups'].items():
                assert item['n']==old['groups'][name]['n']
                for key in ('covered','accurate','hole','too_near','too_far'):
                    assert item['by_method']['H15'][key]==old['groups'][name]['by_method']['H15'][key]
            paired=score['inside_both']
            assert paired['n']==890
            for key in ('covered','both_ok'):
                assert paired['by_method']['H15'][key]==old['inside_both']['by_method']['H15'][key]
            if test:
                for x in [*score['groups'].values(),paired]:
                    assert x['by_method'][methods[0]]==x['by_method'][methods[1]]
                    assert not x['paired']['lost'] and not x['paired']['gain']
            result[domain][layer]=score
    return result
def flags(q):
    return (q['a']>=.5)&(abs(q['dz'])<=.15+.025*q['z'][:,None])
def paired_flags(portions):
    result={}
    for i in ds.FOUR:
        f,r=portions[i,1],portions[i,3]
        common,l,h=np.intersect1d(f['beam'],r['beam'],assume_unique=True,return_indices=True)
        hits=flags(f)[l]&flags(r)[h]
        for beam,row in zip(common,hits):
            result[i,int(beam)]=row
    assert len(result)==890
    return result
def historical(views,scores,rec):
    native=paired_flags(views['primary']['static'])
    alt=paired_flags(views['sensitivity']['static'])
    shown=paired_flags(views['primary']['visible'])
    removed=paired_flags(views['primary']['delete'])
    keys=sorted(native)
    x,y,z,w=[np.stack([r[k] for k in keys]) for r in (native,alt,shown,removed)]
    assert ds.delta(x)==scores['primary']['static']['inside_both']['paired']
    changed=np.any(x!=x[:,0:1],axis=1)
    agree=(y==x).all(1)&changed
    group={}
    if rec is not None:
        terms={(p['raw'],p['beam'],p['camera']):p for p in rec['road_terms']}
        missing={(p['raw'],p['beam'],p['camera']) for p in rec['road_absent']}
        want={(p['raw'],p['beam'],cam) for p in CHANGES for cam in ds.CAM.values()}
        assert set(terms)|missing==want and set(terms).isdisjoint(missing)
    for item in CHANGES:
        i,beam=item['raw'],item['beam']
        state=item['state']
        assert state in ('lost','gained') and bool(native[i,beam][0])==(state=='gained')
        q=group.setdefault(state,dict(n=0,now_pass=0,now_pass_alternate=0))
        q['n']+=1
        q['now_pass']+=int(native[i,beam][1])
        q['now_pass_alternate']+=int(alt[i,beam][1])
        for k,cam in ds.CAM.items():
            ref=item[CAM[k]]
            view=views['primary']['static'][i,k]
            j,=np.flatnonzero(view['beam']==beam)
            assert [view['x'][j],view['y'][j]]==ref['xy'] and view['z'][j]==ref['gt']
            assert abs(view['dz'][j,0]-ref['H15']['dz'])<1.e-6
            if rec is not None:
                key=(i,beam,cam)
                if key in missing:assert view['a'][j,1]<1.e-6
                else:
                    term=terms[key]
                    assert abs(view['a'][j,1]-term['current']['alpha'])<1.e-6
                    assert abs(view['dz'][j,1]-term['current']['dz'])<1.e-6
    return dict(early_four_beams=890,primary_change=ds.delta(x),same_change_alternate=ds.delta(x[agree]),
        removed_vs_visible={m:ds.delta(np.stack([z[:,j],w[:,j]],1)) for j,m in enumerate(ds.METHODS)},
        historical_D15_to_H15=group)
def run(tag,folder,dst):
    test=tag=='check'
    methods=('H15','H15_repeat' if test else 'H'+tag[:-3])
    # The previous module uses these globals solely to name method rows.
    legacy.M=ds.METHODS=legacy.ns['LABELS']=methods
    if test:
        assert folder==H15
        rec,pin=None,sha(H15/'manifest.json')
    else:rec,pin=bind(folder,tag)
    grid=ds.grids(ds.load_meta())
    obs=legacy.witnesses()
    views={d:{k:{} for k in ds.LAYERS} for d in CONVENTIONS}
    rows=[]
    blocks={n:[] for n in GROUPS}
    for i,k in ds.PAIRS:
        data=[maps(H15,i,k,None),maps(folder,i,k,rec)]
        for domain,key in CONVENTIONS.items():
            q=grid[i,k][key]
            x,y=q['x'],q['y']
            for name,(depth,alpha) in ds.LAYERS.items():
                a=np.stack([d[alpha][y,x] for d in data],1)
                dz=np.stack([d[depth][y,x] for d in data],1)-q['z'][:,None]
                views[domain][name][i,k]=dict(q,a=a,dz=dz)
        part,row=reveal(i,k,data,obs)
        blocks[group(i,k)].append(part)
        rows.append(row)
        del data
    delete=aggregate(rows,blocks,methods)
    scores=measure(views,methods,test)
    same=historical(views,scores,rec)
    if test:
        for q in delete['summary'].values():
            assert q['by_method'][methods[0]]==q['by_method'][methods[1]]
            assert q['new_weak_core']==q['restored_core']==q['paired']['gain']==q['paired']['lost']==0
    inputs=dict(legacy=sha(legacy.__file__),pinned=legacy.PINS,prior_27=sha(REG),ray_map=sha(ds.CHECK),
                baseline_manifest=sha(H15/'manifest.json'),capture=sha(HERE/'capture.py'))
    result=dict(status='SELF_CHECK' if test else 'PASS',source=sha(__file__),inputs=inputs,manifest_sha256=pin,
        labels=methods,checkpoint=legacy.ID if test else rec['checkpoint'],baseline_checkpoint=legacy.ID,
        step=15000 if test else rec['step'],views=len(rows),visible=scores,same_beam=same,delete=delete,
        protocol=['Fixed 13 physical views at 960x640. Early front/right use 069,079,084,094. Late right only uses 119,134,154,174,194.',
          'Original static LiDAR samples and ownership masks. Primary floor(uv+0.5), sensitivity floor(uv). Static layer, initial composite and a3-deleted composite all use this same originally visible road.',
          'Hit if alpha >= .5 and |optical Z error| <= .15 + .025 Z m. Joint errors condition on both models covering the same samples. 890 paired beams require a hit in each camera. Disagreement uses the norm of the difference of signed error vectors along camera rays.',
          'Same-beam removed_vs_visible compares before to after deleting a3 within one model. historical_D15_to_H15 is the 27 previously changed static pairs, not a replacement denominator.',
          'Deletion uses fixed 480 eroded a3 core plus repeated training-road projections. The four 960 subpixels share one proxy. Pool transmittance by mean, depth by alpha-weighted mean. No measured post-deletion depth is implied.',
          'Weak alpha < .1, largest 8-connected component in the eroded core includes unsupported cells. Supported metrics exclude cells without repeated road evidence.'])
    assert pin==sha(folder/'manifest.json') and not os.environ['CUDA_VISIBLE_DEVICES']
    if dst.exists():assert read(dst)==json.loads(json.dumps(result)), 'Use --out for an independent result'
    else:ds.write(dst,result)
    assert read(dst)['manifest_sha256']==pin
    print(result['status'],methods,'views',len(rows),'paired',json.dumps(scores['primary']['static']['inside_both']))
    for name,q in delete['summary'].items():
        print(name,q['supported'],[(m,q['by_method'][m]['strong_supported'],q['by_method'][m]['weak']) for m in methods])
    print('RESULT',dst,dst.stat().st_size,sha(dst),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('tag',choices=['check','20000','25000','30000','35000'])
    parser.add_argument('--input',type=Path)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    folder=args.input or (H15 if args.tag=='check' else ROOT/args.tag)
    run(args.tag,folder.resolve(),args.out or HERE/'records'/f'road_{args.tag}.json')

