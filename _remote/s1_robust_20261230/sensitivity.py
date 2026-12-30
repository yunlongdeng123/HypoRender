"""Sensitivity of two frozen 10K diagnostics. CPU 2. No image outputs or fitting.
taskset -c 2 /root/autodl-tmp/envs/hyporender-cpu/bin/python -IB sensitivity.py [--verify]
"""
import os,sys,hashlib,json,time
from pathlib import Path
from collections import defaultdict
os.environ['CUDA_VISIBLE_DEVICES']=''
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
os.sched_setaffinity(0,{2})
os.nice(19-os.nice(0))
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import cross_view as cv
from cross_view import e,np,cv2,s,a,Q,M,Image,labels
assert __debug__ and cv2.getNumThreads()==1 and not cv2.ocl.useOpenCL()
RESULT=HERE/'sensitivity.json'
TAGS=['a'+str(j) for j in cv.COMMON]
# A 480-coordinate uv maps to exactly 2*uv on the native 960 grid, verified
# by projection intrinsics and GT[::2,::2]. PIL scales pixel centres.
# Old: (uv + .5) * [832/480,555/320] - [.5,38.5]
# New: (2*uv + .5) * [832/960,555/640] - [.5,38.5].
OFFSET=-np.array([832/960,555/640],np.float64)*.5
FILES={Path(cv.__file__):'669ea068f600320053d81cc3e9cfaf7f0077f6282f9b3d130ef4eb46ee13e0f5',
    HERE/'shift_test.py':'ec9b76b9c93ad6cd9e93bfd45f35440acb78f6e2ef52ff7da994420cb793f639',
    Q/'cross_view_raw.json':'903c3cd592fc7655bcc81e1136a0a643d42e15b35970d493d93d27a11760a698',
    Q/'shift_raw.json':'65e57d2cf9673d2b1b8ea34f769d45a8c60ea28db700ab27c1b7889ca51fad2e',
    Path(a.__file__):'44a2b7a1a637c0ea8b0556aea53e609e90a0ffc085b33e7890f9fbf001defc65',
    cv.PAIR/'geometry.py':'81b235429bf73e04cfbed89c0a15d91a208c5e9be436278b991c37491aab77cf',
    M/'index.json':'f96e8ad24707aa235c7d98c477b20a4c50347eae0b0ba2aaf52e27f800e7d4eb',
    Path(s.__file__):'be31fc4cbdfa191da0abce16d475b347d377d5c2c028a96a5d6902b6597d372f',
    s.MASK/'manifest.json':s.MASKS}
def frozen():
    for p,v in FILES.items():assert e.sha(p)==v,p
    cross=e.read(Q/'cross_view_raw.json')
    shift=e.read(Q/'shift_raw.json')
    assert cross['script']==FILES[Path(cv.__file__)] and cross['beams']==FILES[M/'index.json']
    assert shift['script']==FILES[HERE/'shift_test.py']
    assert e.sha(HERE/'common.json')==shift['inputs'][-1] and e.read(HERE/'common.json')['mapping']['common']==TAGS
    scene=s.check_inputs()
    logs={}
    for label in labels[1:]:
        root=s.N/'F10' if label=='I10' else e.WORK/label
        path=root/'manifest.json'
        assert e.sha(path)==cross['inputs'][label]
        meta=e.read(path)
        assert meta['status']=='PASS' and meta['resolution']==[960,640] and meta['views']==597
        e.validate_rows(meta,e.ALL,scene)
        logs[label]=(root,meta['files'])
    return scene,logs,cross,shift

def identity_rows(scene,key,im,selected):
    if not selected:return []
    row=scene['index'][key]
    mask=s.MASK/row['file']
    assert e.sha(mask)==row['sha256']
    with np.load(mask,allow_pickle=False) as z:phy=z['physical']
    valid=scene['valid'][key[1]]
    cells=phy.repeat(2,0).repeat(2,1)
    valid480=valid[::2,::2]
    h,w=valid.shape
    candidates=[]
    for r in selected:
        who=int(r['actor'][1:])+1
        dx,dy=np.rint(r['shift']).astype(int)
        assert (dx or dy) and r['actor'] in TAGS and np.count_nonzero((phy==who)&valid480)>=128
        object_mask=(cells==who)&valid&valid480.repeat(2,0).repeat(2,1)
        y,x=np.nonzero(object_mask)
        inside=(x>=abs(dx))&(x<w-abs(dx))&(y>=abs(dy))&(y<h-abs(dy))
        x,y=x[inside],y[inside]
        ok=valid[y-dy,x-dx]&valid[y+dy,x+dx]
        x,y=x[ok],y[ok]
        assert len(x)==r['n']
        same=object_mask[y-dy,x-dx]&object_mask[y+dy,x+dx]
        gt=im['real'][y,x].astype('i2')
        err=np.stack([np.abs(im['I10'][y-sign*dy,x-sign*dx]-gt).sum(1,dtype='i4')
                      for sign in (0,1,-1)])
        full=err.sum(1,dtype='i8')
        triple=err[:,same].sum(1,dtype='i8')
        np.testing.assert_allclose(full/(3*len(x)),r['mae'],atol=1.e-10,rtol=0)
        candidates.append(dict(actor=r['actor'],raw=r['raw'],cam=r['cam'],speed=r['speed'],
                              full=(len(x),full),interior=(int(same.sum()),triple)))
    return candidates

def shift_result(rows):
    def measure(rows,name):
        if not rows:return dict(n=0,pixels=0)
        counts=np.array([r[name][0] for r in rows],dtype='i8')
        assert np.all(counts>0)
        errors=np.stack([r[name][1] for r in rows])
        means=errors/(3*counts[:,None])
        equal=means.mean(0)
        pooled=errors.sum(0)/(3*counts.sum())
        return dict(n=len(rows),pixels=int(counts.sum()),raws=len(set(r['raw'] for r in rows)),
                    observation_mae=equal.tolist(),pixel_mae=pooled.tolist(),
                    observation_delta=float(equal[1]-equal[0]),pixel_delta=float(pooled[1]-pooled[0]),
                    better_vs_base=int((means[:,1]<means[:,0]).sum()),
                    better_vs_opposite=int((means[:,1]<means[:,2]).sum()))
    matched=[r for r in rows if r['interior'][0]]
    prior=measure(rows,'full')
    inner=measure(matched,'interior')
    if not rows:return dict(n=0)
    return dict(n=len(rows),original=prior,original_same_observations=measure(matched,'full'),triple=inner,
                lost_pixels=prior['pixels']-inner['pixels'],empty=len(rows)-len(matched))

def patches(data,k,x,y):
    l={t:a.patches(data[0][t],x) for t in labels}
    r={t:a.patches(data[k][t],y) for t in labels}
    return l,r
def beam_rows(data,i,key,k,p,expected):
    rows=[]
    for t in np.unique(p[:,4].astype(int)):
        actor=f'a{t-1}' if t else 'static'
        if t and actor not in TAGS:continue
        q=p[p[:,4]==t]
        keep=a.valid(q[:,:2])&a.valid(q[:,2:4])
        if int(keep.sum())<30:continue
        q=q[keep]
        assert len(np.unique(q[:,6]))==len(q)
        ref=expected[(i,key,actor)]
        assert len(q)==ref['beams']
        x,y=q[:,:2],q[:,2:4]
        # Original valid guard = search radius 8 + 3, Gaussian support radius 2.
        # The 0.434 px common correction leaves > 2 px to every outer sample.
        xx,yy=(x+OFFSET).astype('f'),(y+OFFSET).astype('f')
        for v in (xx,yy):
            assert np.all(v>=a.R+2) and np.all(v<np.array([832,480])-a.R-2)
        inner=a.valid(xx)&a.valid(yy)
        l,r=patches(data,k,x,y)
        cl,cr=patches(data,k,xx,yy)
        old=ref['match']
        new={}
        for tag in labels:
            original=cv.calc(l[tag],r[tag])
            assert original==old[tag],(i,key,actor,tag)
            new[tag]=cv.calc(cl[tag],cr[tag])
            if tag!='real':
                new[tag+'_ref_front']=cv.calc(cl['real'],cr[tag])
                new[tag+'_ref_side']=cv.calc(cl[tag],cr['real'])
        assert set(new)==set(old)
        rows.append(dict(raw=i,actor=actor,pair=key,beams=len(q),edge=int((~inner).sum()),old=old,new=new))
    return rows
def mean(nums):return round(float(np.mean(nums)),6) if len(nums) else None
def view_result(rows,controls=False):
    def ok_all(r,v):return all(r[v][tag]['ok'] for tag in labels)
    shared=[r for r in rows if ok_all(r,'old') and ok_all(r,'new')]
    out=dict(n=len(rows),beams=sum(r['beams'] for r in rows),raws=len(set(r['raw'] for r in rows)),
             old_all_ok=sum(ok_all(r,'old') for r in rows),new_all_ok=sum(ok_all(r,'new') for r in rows),
             both_all_ok=len(shared),edge_beams=sum(r['edge'] for r in rows),models={})
    if not rows:return out
    for tag in (rows[0]['old'] if controls else labels):
        same=[r for r in rows if r['old'][tag]['ok'] and r['new'][tag]['ok']]
        rec={'paired_valid':len(same)}
        for mode in ('old','new'):
            good=[r[mode][tag]['px'] for r in rows if r[mode][tag]['ok']]
            rec[mode]=dict(ok=len(good),le2=sum(x<=2 for x in good),px=mean(good),
                   paired_px=mean([r[mode][tag]['px'] for r in same]),
                   shared_px=mean([r[mode][tag]['px'] for r in shared]) if tag in labels else None)
        rec['mean_abs_change']=mean([abs(r['new'][tag]['px']-r['old'][tag]['px']) for r in same])
        rec['status_flips']=sum(r['old'][tag]['ok']!=r['new'][tag]['ok'] for r in rows)
        out['models'][tag]=rec
    return out

def build():
    started=time.monotonic()
    print('start',s.resources(),flush=True)
    scene,src,cross,shifts=frozen()
    selected=defaultdict(list)
    for r in shifts['rows']:
        if r['nonzero']:selected[r['raw'],e.CAMS[r['cam']]].append(r)
    assert sum(map(len,selected.values()))==959
    expected={(r['raw'],r['pair'],r['actor']):r for r in cross['rows']}
    assert len(expected)==len(cross['rows'])
    motion=e.read(M/'index.json')
    assert motion['script']==FILES[cv.PAIR/'geometry.py'] and len(motion['rows'])==199
    shifts_out=[];beam_out=[]
    for i,row in enumerate(motion['rows']):
        f=M/f'{i:03}.npz'
        assert row['raw']==i and e.sha(f)==row['sha256']
        data={}
        for j,c in enumerate(e.CAMS):
            key=(i,c)
            im=cv.frame(scene,src,key)
            shifts_out.extend(identity_rows(scene,key,im,selected[key]))
            data[j]={name:a.gray(np.asarray(Image.fromarray(rgb).resize((832,555),
                Image.Resampling.BILINEAR).crop((0,38,832,518)))[:,:,::-1].copy()) for name,rgb in im.items()}
        with np.load(f,allow_pickle=False) as z:
            for k,key in ((1,'LF'),(2,'FR')):
                beam_out.extend(beam_rows(data,i,key,k,z[key],expected))
        if i%40==0:print(i,len(shifts_out),len(beam_out),round(time.monotonic()-started,2),s.resources(),flush=True)
    assert len(shifts_out)==len({(r['raw'],r['cam'],r['actor']) for r in shifts_out})==959
    assert len(beam_out)==len(expected) and {(r['raw'],r['pair'],r['actor']) for r in beam_out}==set(expected)
    def bycam(rows):
        return {c:shift_result([r for r in rows if r['cam']==j]) for j,c in enumerate(e.CAMS)}
    shift=dict(all=shift_result(shifts_out),cameras=bycam(shifts_out),by_actor={},
           fast=shift_result([r for r in shifts_out if r['speed']>=4]),
           empty=[dict(raw=r['raw'],actor=r['actor'],camera=e.CAMS[r['cam']]) for r in shifts_out if not r['interior'][0]])
    for actor in TAGS:
        v=[r for r in shifts_out if r['actor']==actor]
        shift['by_actor'][actor]=dict(shift_result(v),cameras=bycam(v))
    cross_checks={}
    for actor in ['vehicle','static',*TAGS]:
        active=[r for r in beam_out if (r['actor']!='static' if actor=='vehicle' else r['actor']==actor)]
        cross_checks[actor]=dict(view_result(active,actor in ['vehicle','static','a3']),
                 cameras={pair:view_result([r for r in active if r['pair']==pair]) for pair in ('LF','FR')})
    assert cross_checks['vehicle']['n']==242 and cross_checks['static']['n']==364
    assert shift['all']['original']['pixels']==6512397 and shift['all']['triple']['pixels']==5817811
    sources={str(p):d for p,d in FILES.items()}
    sources.update({str(root/'manifest.json'):cross['inputs'][tag] for tag,(root,_) in src.items()})
    for p,h in sources.items():assert e.sha(p)==h
    doc=dict(status='PASS',schema='scene065.sensitivity.v1',source=e.sha(__file__),inputs=sources,
        protocol=['All summaries are offline paired diagnostics. No training or official scores changed.',
                  'Shift uses the recorded 959 nonzero integer corrections. MAE triples are original, proposed, opposite in RGB 8-bit. Positive delta is worse.',
                  'Fixed original GT support compared with its subset whose I10 source pixels at both shifts retain the same physical identity tag. This is label support, not per-render instance proof. Missing interior samples are excluded, never imputed.',
                  'Observation MAE weights each actor/raw/camera observation equally. Pixel MAE weights each retained pixel equally. Original_same_observations removes cases with no interior.',
                  'Cross-view points are fixed historical first returns, originally gated by semantic and projected identity. LF means front to left, FR means front to right. The exact original beam list, search grid, 832x480 canvas and matching thresholds are preserved.',
                  'Apply the same additive correction to both camera coordinates to account for 960 native pixel centers. Edge_beams counts old valid points that would fail the stricter guard after translation. They still have sufficient interpolation and blur margin.',
                  'px is mean bidirectional shift magnitude in 832 canvas pixels on successes. le2 counts valid successes within 2 px. paired_px restricts to successful old and new for the given model. shared_px restricts to rows successful under both coordinates for GT and all three models. The groups are not vehicle balanced.'],
        canvas_delta_xy=OFFSET.tolist(),shift=shift,cross_view=cross_checks)
    result=(json.dumps(doc,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode()
    assert len(result)<500000 and not RESULT.is_symlink()
    if '--verify' in sys.argv:assert RESULT.read_bytes()==result
    else:RESULT.write_bytes(result)
    print('PASS',len(result),e.digest(result),round(time.monotonic()-started,2),s.resources())
if __name__=='__main__':
    assert sys.argv[1:] in ([],['--verify'])
    build()

