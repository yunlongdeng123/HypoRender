"""Native 960 side-camera reprojection, matched 480 replay, no Gaussian training."""
from pathlib import Path
from collections import Counter,defaultdict
import sys,os,inspect,io,struct,hashlib,json
here=Path(__file__).resolve().parent
side=here.parent/'side'
sys.path.insert(0,str(side))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(side/'prepare.py')=='1afcb1b4ebdbc5fec75075fcd8c7f3eb1be84decb16ebdb80e836fe945cf029c'
assert sha(side/'manifest.json')=='976607e75c5580fe047933258bde41d1712f9c8be6163805f21c1eae9801d6a4'
import prepare as p
from prepare import g,np,cv2,a,kernel,views,train,actors
assert __debug__ and len(os.sched_getaffinity(0))==1 and os.environ['CUDA_VISIBLE_DEVICES']==''
cache=p.OUT.parent/'precision'
manifest=g.read(side/'manifest.json')
assert manifest['training_raw']==train and all(p.sha(k)==v for k,v in manifest['pins'].items())
# Re-run continuous Brown, readout, exposure and moving-surface projection at 2K.
assert p.src.count("K=np.array(v['K'])")==1 and p.src.count('480/c.width,320/c.height')==1
text=p.src.replace("K=np.array(v['K'])","K=np.diag([2.,2.,1.])@np.array(v['K'])").replace('480/c.width,320/c.height','960/c.width,640/c.height')
scope=dict(vars(g))
exec(text+'    return idx,uv,z,err1\n',scope)
high_project=scope['project']
# 480 angular guard unchanged. Also expose all rays before nearest-per-pixel arbitration.
src=inspect.getsource(p.nearest_grid)
assert src.count('return good,coords')==1
loc={}
exec(src.replace('return good,coords','pre=good.copy();pre[i]=correct&clear;center=pre.copy();center[i]=(ids[i]>0)&(ids[i]==label[y,x])&(err[i]<1.25);return good,coords,pre,center'),vars(p).copy(),loc)
coarse=loc['nearest_grid']
def winners(uv,z,ids,offset):
    xy=np.floor(uv+offset).astype('i8')
    i=np.flatnonzero((xy[:,0]>=0)&(xy[:,0]<960)&(xy[:,1]>=0)&(xy[:,1]<640)&(z>1)&(z<80))
    cell=xy[i]@np.array([1,960])
    top=a.nearest(np.arange(len(i)),cell,z[i])
    rank=i[top]
    # Check all native-grid returns before semantics. Forbid near conflicting owners.
    slot=np.searchsorted(cell[top],cell)
    bad=(ids[i]!=ids[rank[slot]])&(z[i]-z[rank[slot]]<=.15+.025*z[i])
    conflicted=np.zeros(len(rank),bool);conflicted[slot[bad]]=True
    keep=np.zeros(len(z),bool)
    keep[rank[~conflicted]]=True
    return keep,xy
def recheck(K,uv,z):
    K=np.diag([2.,2.,1.])@K
    M=p.ns['getProjectionMatrixCenterShift'](.01,1000.,K[0,2],K[1,2],K[0,0],K[1,1],960,640)
    xyz=(np.c_[uv,np.ones(len(uv))]@np.linalg.inv(K).T)*z[:,None]
    q=np.c_[xyz,np.ones(len(uv))].astype('f')@M.T
    ndc=q[:,:2]*(1./(q[:,3:]+np.float32(1.e-7)))
    return ((ndc+np.float32(1))*np.array([960,640],'f')-np.float32(1))*np.float32(.5)
def collision(pix,z):
    ix=np.lexsort((z,pix))
    starts=np.flatnonzero(np.r_[True,np.diff(pix[ix])!=0]) if len(pix) else np.array([],int)
    ends=np.r_[starts[1:],len(ix)]-1 if len(pix) else starts
    crowded=ends>starts
    lo=z[ix[starts[crowded]]];hi=z[ix[ends[crowded]]]
    diff=hi-lo
    return dict(rays=len(pix),cells=len(starts),multi_cells=len(diff),excess=len(pix)-len(starts),
                gt_5cm=int((diff>.05).sum()),gt_10cm=int((diff>.10).sum()),
                gt_30cm=int((diff>.30).sum()),outside_band=int((diff>.15+.025*lo).sum())),diff
class Group:
    def __init__(self):
        self.counts=Counter()
        self.stats=defaultdict(Counter)
        self.spans=defaultdict(list)
        self.errors=defaultdict(list)
    def add(self,mask,candidate,edge,raw,qualified,low,hi,unrounded_lo,unrounded_hi,uve,z,err,px,px2):
        ng=lambda group:int((group&mask).sum())
        both=ng(low&hi);n=ng(low);m=ng(hi)
        self.counts.update(views=int(mask.any()),views_with_low=int(n>0),views_with_high=int(m>0),
             coarse_semantic_centers=ng(candidate),outside_core=ng(edge),core_rays=ng(raw),
             before_nearest=ng(qualified),low=n,fixed_high=n,high=m,
             shared=both,added=m-both,lost=n-both,net=m-n,
             raw_low=ng(unrounded_lo),raw_high=ng(unrounded_hi),
             raw_added=ng(unrounded_hi&~unrounded_lo),raw_lost=ng(unrounded_lo&~unrounded_hi))
        for group,name in [(raw,'body'),(qualified,'visible')]:
            selected=group&mask
            for cell,suffix in [(px,'480'),(px2,'960')]:
                k=name+'_'+suffix
                tab,diff=collision(cell[selected],z[selected])
                self.stats[k].update(tab)
                if len(diff):self.spans[k].append(diff)
        t=mask&low
        if n:
            for scale in [1,2]:
                pos=scale*uve[t]
                self.errors['quantization_'+str(480*scale)].append(np.linalg.norm(np.floor(pos)+.5-pos,axis=1)/scale)
            self.errors['cp_reprojection'].append(err[t])
    def render(self):
        d=dict(self.counts);d['net_pct']=100*d['net']/max(1,d['low'])
        def summary(seq):
            if not seq:return None
            x=np.concatenate(seq)
            return dict(n=len(x),rms=float(np.sqrt((x*x).mean())),p50=float(np.median(x)),p95=float(np.percentile(x,95)),peak=float(x.max()))
        return dict(counts=d,collision={k:dict(v,spread_m=summary(self.spans[k])) for k,v in self.stats.items()},
                    rms_and_quantiles_in_480px={k:summary(v) for k,v in self.errors.items()})
def audit(raw,frame,c,xyz,cp,beam,t,owner,vel,groups,save):
    name=g.CAM[c.name]
    key=f'{raw:03d}_{name}.npz'
    view=views[raw,name]
    ref=g.V[raw,name]
    K=np.asarray(view['K'])
    assert raw in train and a.visits[raw,name]>0
    valid=g.support(ref,'valid')>0
    sem=g.support(ref,'semantic')
    instance=g.support(ref,'instance')
    vehicle=valid&np.isin(instance,actors)&np.isin(sem,np.arange(13,19))
    label=np.where(vehicle,instance,0).astype('B')
    core=vehicle&(cv2.erode(label,kernel,borderType=cv2.BORDER_CONSTANT,borderValue=0)==label)&(cv2.dilate(label,kernel)==label)
    dep=np.load(io.BytesIO(g.check(view['depth'],ref['input_sha256']['depth'])))['depth']
    near=cv2.erode(np.where(dep>0,dep,np.float32(1.e4)),kernel)
    ix,uv,z,err=p.project(raw,frame,c,xyz,cp,t,vel)
    ix2,uv2,z2,err2=high_project(raw,frame,c,xyz,cp,t,vel)
    assert np.array_equal(ix,ix2) and np.array_equal(uv*2,uv2) and np.array_equal(z,z2) and np.array_equal(err*2,err2)
    assert len(np.unique(beam[ix]))==len(ix)
    ids=owner[ix]
    r0,q0,v0,c0=coarse(uv,.5,z,ids,label,core,near,err)
    r1,q1,v1,c1=coarse(uv,0.,z,ids,label,core,near,err)
    h0,_=winners(uv2,z,ids,.5)
    h1,q2=winners(uv2,z,ids,0.)
    px=q1@np.array([1,480]);px2=q2@np.array([1,960])
    assert np.array_equal(q2//2,q1)
    center=c0&c1
    raw_body=center.copy()
    raw_body[center]&=core[q0[center,1],q0[center,0]]&core[q1[center,1],q1[center,0]]
    valid_rays=v0&v1
    assert (raw_body[valid_rays]).all()
    rel=np.flatnonzero(valid_rays)
    old=dep.flat[px[rel]]
    valid_rays[rel]&=(old==0)|(old>z[rel]+.15+.025*z[rel])
    lo=valid_rays&r0&r1
    high=valid_rays&h0&h1
    unrounded_lo=lo.copy();unrounded_hi=high.copy()
    sel=np.flatnonzero(lo)
    loc=p.replay(K,uv[sel],z[sel])
    lo[sel]&=(np.floor(loc+.5)==q1[sel]).all(1)
    s=np.flatnonzero(lo)
    order=s[np.argsort(px[s])]
    hi=px2[order].astype('i8')
    pix=px[order].astype('i8')
    assert np.array_equal((hi//960//2)*480+(hi%960//2),pix)
    assert len(np.unique(hi))==len(hi)
    src=p.OUT/key
    assert sha(src)==manifest['files'][key]
    with np.load(src,allow_pickle=False) as orig:
        assert np.array_equal(orig['pix'],pix) and np.array_equal(orig['z'],z[order].astype('f'))
        assert np.array_equal(orig['old'],dep.flat[pix]) and np.array_equal(orig['actor'],ids[order])
    check=recheck(K,uv2,z)
    unstable=(np.floor(check+.5)!=q2).any(1)
    high_peak=float(abs(check[lo|high]-uv2[lo|high]+.5).max(initial=0))
    assert high_peak<.0002
    floating=int((unstable&lo).sum())
    discarded=int((unstable&high).sum())
    high&=~unstable
    assert len(np.unique(px2[high]))==int(high.sum())
    if save:
        stream=io.BytesIO()
        np.savez(stream,pix=pix,hi=hi)
        p.commit(cache/key,stream.getvalue())
    values=(center,center&~raw_body,raw_body,valid_rays,lo,high,unrounded_lo,unrounded_hi,uv,z,err,px,px2)
    for group in ('both',name):groups[group].add(np.ones(len(z),bool),*values)
    for tag in np.unique(ids[center]):groups[name+'/'+g.aliases[int(tag)]].add(ids==tag,*values)
    return key,[raw,name,len(pix),int(high.sum()),int((high&~lo).sum()),int((lo&~high).sum()),floating,discarded],high_peak
def main(save):
    if save:cache.mkdir(exist_ok=True,parents=True)
    days=train if save else [36,50,80,162]
    groups=defaultdict(Group)
    files={};records=[];peak=0.
    h=hashlib.sha256()
    with a.path.open('rb') as f:
        for j,raw in enumerate(days):
            crc=a.meta['frames'][raw]['CRC32C']
            assert raw%5!=4 and a.meta['frames'][raw]['raw']==raw
            f.seek(crc['header_offset'])
            header=f.read(12)
            length=struct.unpack('<QI',header)[0]
            assert length==crc['payload_length'] and length<64_000_000
            block=f.read(length+4)
            assert len(block)==length+4
            h.update(header+block)
            frame=g.pb.Frame.FromString(block[:-4])
            del block
            assert frame.context.name==g.candidates['context_id']
            xyz,cp,beam,t=g.returns(frame,False)
            owner,vel=g.moving(frame,xyz)
            for c in frame.context.camera_calibrations:
                if c.name not in (2,3):continue
                key,row,m=audit(raw,frame,c,xyz,cp,beam,t,owner,vel,groups,save)
                assert key not in files
                files[key]=sha(cache/key) if save else None
                peak=max(peak,m)
                records.append(row)
            del xyz,cp,beam,t,owner,vel,frame
            if (j+1)%20==0:print('raw',raw,'files',len(files),'peak KiB',a.resource.getrusage(a.resource.RUSAGE_SELF).ru_maxrss,flush=True)
    assert len(files)==2*len(days)
    metrics={k:v.render() for k,v in groups.items()}
    for k in ['both',g.CAM[2],g.CAM[3],g.CAM[3]+'/a3',g.CAM[3]+'/a17']:
        if k in metrics:print(k,metrics[k]['counts'])
    print('collision',metrics['both']['collision'])
    if not save:return
    assert h.hexdigest()==manifest['source_training_sha256'] and files.keys()==manifest['files'].keys()
    assert metrics['both']['counts']['low']==manifest['combined']['targets']
    for name in [g.CAM[2],g.CAM[3]]:
        for key in ['low','high','added','lost','net','core_rays','before_nearest']:
            assert sum(v['counts'][key] for k,v in metrics.items() if k.startswith(name+'/'))==metrics[name]['counts'][key]
    out=dict(source_sha256=sha(Path(__file__)),side=sha(side/'manifest.json'),side_prepare=sha(side/'prepare.py'),
             files=files,training_raw=train,source_training_sha256=h.hexdigest(),metrics=metrics,
             columns=['raw','camera','low','high','added','lost','fixed_high_float_boundary','native_high_float_boundary_excluded'],
             records=records,projection_peak_px=peak,fixed_high_float_boundary=sum(r[-2] for r in records),native_high_float_boundary_excluded=sum(r[-1] for r in records),
             rules=['Raw TOP returns reprojected using the original timing, Brown correction, readout and per-beam owner motion with physically scaled intrinsics. Each side/time counted separately. Confirmed uv960 exactly twice continuous uv480, Z unchanged.',
                    'Fixed high: identical original selected beams, pix sorted as side cache. Native hi index = floor(2v)*960 + floor(2u). Subpixel address only, no additional measurements. A float32 raster replay can cross a small number of exact boundaries; the fixed map always uses the mathematical floor.',
                    'Native high: reselect nearest on both 960 raster and sensor grids over all returns, then reapply original 480 same-owner 3x3 semantic cores, original angular visibility, mixed-owner/static/CP guards and prior conflict classification at the parent. No high-res identity masks or static targets inferred. Discard high float32 boundary discrepancies. Net allows losses for changes in sensor cell phase. Counts with raw_ prefix use pure mathematical quantization before float32 boundary exclusions at either size.',
                    'Collision counts use a common beam pool prior to winner arbitration. Body: both coarse 3x3 identity and semantic cores plus CP and range. Visible: additionally require unmodified angular, ownership, prior and occlusion guards. Spread is farthest minus nearest in each multi-hit raster cell, outside band means >.15+.025*nearest. Quantization and CP residuals use the original fixed beams and 480 pixel units.',
                    'Edge count outside_core is dual-center identity support rejected by either 3x3 core before occlusion tests. It is neither missing ground truth nor a prediction of high-resolution gains.'])
    payload=(json.dumps(out,allow_nan=False,separators=(',',':'))+'\n').encode()
    p.commit(here/'summary.json',payload)
    print('OK',sha(here/'summary.json'),len(payload),peak,out['fixed_high_float_boundary'],out['native_high_float_boundary_excluded'])
if __name__=='__main__':main('--sample' not in sys.argv)

