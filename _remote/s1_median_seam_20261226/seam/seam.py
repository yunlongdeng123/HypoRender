"""Frozen intra-view seam diagnostic. CPU only. Uses no prediction values to locate angular boundaries or select real-image pixels."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse,io,hashlib,json
from pathlib import Path
import numpy as np
import cv2
cv2.setNumThreads(1)
HERE=Path(__file__).resolve().parent
W=Path('/root/autodl-tmp/_wsjob')
BASE=W/'s1_road_fov_20261225/road/job/holdout'
PIN='8f69fd748375f8bdd5a46ce7eb86cbf587988fc98c66e467ac0ded7973206be9'
VIEWS=W/'S1_full_scene_retrain_20261206/prepared/views.json'
VIEW_SHA='193e3c0afe11e9d551db21a22bf2f7697a6fcb7dc96e2943cd0b534cae2a69f4'
CAM={1:'CAM_FRONT',2:'CAM_FRONT_LEFT',3:'CAM_FRONT_RIGHT'}
HELD=list(range(4,199,5))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert __debug__ and sha(VIEWS)==VIEW_SHA
V={(d['raw'],k):d for d in json.loads(VIEWS.read_bytes()) for k,c in CAM.items() if c==d['camera']}
def image(v,k):
    p=Path(v[k]);a=p.read_bytes()
    assert hashlib.sha256(a).hexdigest()==(v['sha256'] if k=='image' else v['input_sha256'][k])
    if k=='semantic':return np.load(io.BytesIO(a),allow_pickle=False)
    if k=='depth':
        with np.load(io.BytesIO(a),allow_pickle=False) as f:return f['depth']
    return cv2.imdecode(np.frombuffer(a,'B'),-1)
def luma(x):
    assert x.shape==(320,480,3) and x.dtype==np.uint8
    return x@np.array([.0722,.7152,.2126])
def edge(i,cam,partner,inverse_z=0.):
    # Coordinates are zero-based pixel centres. Source calibration uses K ray coordinates, with xy + 0.5.
    src=V[i,cam];dst=V[i,partner]
    K=np.asarray(src['K']);k=np.asarray(dst['K'])
    p=np.linalg.solve(np.asarray(dst['T_source_world_from_camera']),np.asarray(src['T_source_world_from_camera']))
    A=k@p[:3,:3]@np.linalg.inv(K)
    b=k@p[:3,3]
    # Shooting from shared pixels toward the non-overlap region. R+ and F-to-L+ cross x=480.
    sign=1 if (cam,partner) in ((3,1),(1,2)) else -1
    axis=480 if sign==1 else 0
    line=A[0]-axis*A[2]
    bias=b[0]-axis*b[2]
    y=np.arange(320)
    u=-(line[1]*(y+.5)+line[2]+bias*inverse_z)/line[0]
    p=np.column_stack((u,y+.5,np.ones(320)))@A.T+np.asarray(inverse_z).reshape(-1,1)*b
    assert np.max(abs(p[:,0]/p[:,2]-axis))<1.e-5
    yr=p[:,1]/p[:,2]
    return u-.5,(p[:,2]>0)&(yr>=.5)&(yr<319.5),sign
def source(v):
    valid=image(v,'valid')>0
    gt=luma(image(v,'image'))
    seg=image(v,'semantic')
    labels=image(v,'instance')
    dep=image(v,'depth')
    assert all(a.shape==(320,480) for a in (valid,gt,seg,labels,dep))
    return dict(valid=valid,gt=gt,seg=seg,actor=labels,depth=dep)
def holdout(p,base=False):
    d=json.loads((p/'manifest.json').read_bytes())
    if base:assert d['checkpoint']==PIN
    assert not d['smoke'] and d['step']==5000 and len(d['views'])==117
    paths={}
    for row in d['views']:
        i=row['raw'];cam=row['camera'];fn=p/'pred'/f'{i:03}_{cam}.png'
        assert row['held'] and i in HELD and sha(fn)==row['output']['sha256']
        paths[i,cam]=fn
    assert len(paths)==117
    return paths,dict(path=str(p),manifest=sha(p/'manifest.json'),checkpoint=d['checkpoint'])

def road_edge(i,k,j,data):
    # Estimate orientation-specific horizon via median sparse measured optical depth in a local road patch.
    # Early/late frame projection is calibrated independently. No visibility is inferred from this approximation.
    u,ok,s=edge(i,k,j)
    depth=data['depth']
    mask=(data['seg']==0)&data['valid']&(depth>1)&(depth<65)
    iz=np.zeros(320)
    for _ in range(2):
        good=np.zeros(320,bool)
        for y in np.flatnonzero(ok):
            x=int(round(u[y]))
            idx=np.s_[max(0,y-3):min(320,y+4),max(0,x-24):max(0,min(480,x+25))]
            z=depth[idx][mask[idx]]
            if len(z)>=5:
                med=np.median(z)
                if np.median(abs(z-med))<.12*med:
                    iz[y]=1./med
                    good[y]=True
        u,ok,s=edge(i,k,j,iz)
    return u,ok&good,s
def strips(i,k,j,data,kind,models):
    c=data[k]
    if kind=='sky':
        u,ok,s=edge(i,k,j); m=(c['seg']==10)&c['valid']
    else:
        u,ok,s=road_edge(i,k,j,c);m=(c['seg']==0)&c['valid']
    m=cv2.erode(m.astype('B'),np.ones((3,3),'B'),borderValue=0,borderType=cv2.BORDER_CONSTANT)>0
    # Centre and two control profiles use exactly the same rows. Protect both sides from texture edges.
    y=np.arange(320)
    x=np.rint(u).astype(int)
    step=18
    extent=step+8
    offsets=np.arange(-extent,extent+1)
    coords=x[:,None]+s*offsets
    index=(y[:,None],coords.clip(0,479))
    ok &= (coords>=0).all(1)&(coords<480).all(1)&m[index].all(1)
    gt=c['gt'][index]
    ok &= np.ptp(gt,axis=1)<=16.
    if ok.sum()<3:return None
    idx=y[ok]
    stacked=np.stack([gt[ok],*[q[index][ok] for q in models]],axis=0)
    # Compare horizontal strips, signed from shared to exclusive.
    profile=np.stack([stacked[...,extent+d+3:extent+d+9].mean(-1)-stacked[...,extent+d-8:extent+d-2].mean(-1) for d in range(-step,step+1)],axis=-1)
    # Primary analysis uses the same rows throughout. Summaries aggregate time after within-image averaging.
    g=profile.mean(1)
    residual=profile-profile[:1]
    b=g[:,step];ctrl=g[:,[0,-1]].mean(1)
    seam=b-ctrl
    row_delta=residual[...,step]-.5*(residual[...,0]+residual[...,-1])
    excess=residual.mean(1)
    peak=np.argmax(abs(excess),axis=-1)-step
    return dict(raw=int(i),view=CAM[k],partner=CAM[j],orientation=s,rows=len(idx),x=float(np.median(u[ok])),
        y_limits=[int(idx[0]),int(idx[-1])],kind=kind,
        boundary=b.tolist(),control_shared=g[:,0].tolist(),control_exclusive=g[:,-1].tolist(),excess=seam.tolist(),
        signed_effect=(seam-seam[0]).tolist(),abs_effect=np.abs(row_delta).mean(1).tolist(),
        abs_boundary=np.abs(residual[...,step]).mean(1).tolist(),
        abs_control=(.5*(np.abs(residual[...,0]).mean(1)+np.abs(residual[...,-1]).mean(1))).tolist(),
        peak_offset_px=peak.tolist(),peak_residual=excess[np.arange(len(peak)),peak+step].tolist(),
        profile=g.round(5).tolist())

def sky_pairs(i,data,preds):
    # Static rays at infinity, visible sky in both views. A dedicated luma diagnostic independent of LiDAR.
    k,j=3,1
    src,dst=V[i,k],V[i,j]
    K=np.asarray(src['K']);Q=np.asarray(dst['K'])
    C=np.asarray(src['T_source_world_from_camera']);D=np.asarray(dst['T_source_world_from_camera'])
    H=Q@np.linalg.solve(D[:3,:3],C[:3,:3])@np.linalg.inv(K)
    masks={c:cv2.erode(((data[c]['seg']==10)&data[c]['valid']).astype('B'),np.ones((7,7),'B'),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0 for c in [k,j]}
    yy,xx=np.where(masks[k])
    xyz=np.stack([xx+.5,yy+.5,np.ones(len(xx))])
    q=H@xyz;uv=q[:2]/np.maximum(q[2],1.e-8)-.5
    u,v=uv
    sel=(q[2]>.1)&(u>0)&(u<479)&(v>0)&(v<319)
    sel&=masks[j][np.rint(v).astype(int).clip(0,319),np.rint(u).astype(int).clip(0,479)]
    if sel.sum()<30:return None
    x,y=xx[sel],yy[sel]
    f,g=u[sel],v[sel]
    def sample(frame):
        a,b=f.astype(int),g.astype(int)
        dx,dy=f-a,g-b
        return ((1-dx)*(1-dy)*frame[b,a]+dx*(1-dy)*frame[b,a+1]+(1-dx)*dy*frame[b+1,a]+dx*dy*frame[b+1,a+1])
    true={k:data[k]['gt'],j:data[j]['gt']}
    vals=np.stack([p[k][y,x]-sample(p[j]) for p in [true,*preds]])
    return dict(raw=i,n=len(x),signed=vals.mean(1).tolist(),mae=np.abs(vals).mean(1).tolist(),residual=np.abs(vals-vals[:1]).mean(1).tolist())
def mean(rows,key):
    a=np.array([r[key] for r in rows])
    return a.mean(0).tolist()
def summary(rows):
    if not rows:return dict(n=0)
    keys=['boundary','control_shared','control_exclusive','excess','signed_effect','abs_effect','abs_boundary','abs_control','profile']
    out={key:mean(rows,key) for key in keys}
    raw=np.asarray([r['raw'] for r in rows])
    x=np.asarray([r['x'] for r in rows])
    mat=np.stack([r['signed_effect'] for r in rows])
    d=np.diff(mat,axis=0)[np.diff(raw)==5]
    peak=np.asarray([r['peak_offset_px'] for r in rows])[:,1:]
    rng=np.random.default_rng(651)
    blocks=np.unique(raw//20)
    sample=rng.choice(blocks,(3000,len(blocks)),replace=True)
    weights=(sample[:,:,None]==(raw//20)[None,None,:]).sum(1)
    boot=(weights@mat)/weights.sum(1)[:,None]
    return dict(out,n=len(rows),rows=sum(r['rows'] for r in rows),x_p10_50_90=np.percentile(x,[10,50,90]).tolist(),
        blocks=len(blocks),times_positive=(mat>0).sum(0).tolist(),signed_effect_ci95=np.percentile(boot,[2.5,97.5],axis=0).tolist(),
        peak_offset_models_p10_50_90=np.percentile(peak,[10,50,90],axis=0).tolist(),peak_within_6=(np.abs(peak)<=6).sum(0).tolist(),
        adjacent_times=len(d),abs_change=np.mean(abs(d),0).tolist() if len(d) else None,raws=raw.tolist())

def run(other=None):
    baseline,bt=holdout(BASE,True)
    sources=[baseline];provenance=[bt]
    if other:
        path,meta=holdout(Path(other));sources.append(path);provenance.append(meta)
    result=dict(source=sha(__file__),views_sha=VIEW_SHA,source_holdouts=provenance,methods=['real','road']+(['candidate'] if other else []),
        definitions=dict(luma='Y prime on RGB8, 0.2126R + 0.7152G + 0.0722B, no exposure normalization.',
        frame='480x320 physical original views, raw 004 to 194 by 5. Per-raw averages. Bootstrap pairs 20 raw (2s) fixed blocks, 3000 draws.',
        edge='Other camera nominal x FOV boundary projected onto target camera using calibrated exposure poses. Sky at infinity. Road approximated with local median measured optical depth, no occlusion guarantee.',
        selection='Rows in calibrated shared vertical extent. All pixels from -26 to +26 valid, eroded class exact in real, within-row real luma range <=16. At least 3 rows per time. No selection on rendered brightness.',
        boundary='Direction shared to exclusive. Mean luma of +3..+8 minus -8..-3, oriented horizontally. Controls repeat at -18,+18 px on the same rows.',
        signed_effect='Rendered boundary minus control mean, then subtract identical real contrast. abs_effect averages absolute paired row differences.',
        peak='Secondary only. Location maximizing absolute row-mean residual within +/-18 px, measured relative to calibrated boundary. Peak vectors omit GT in summaries.',
        sky='Same world direction, eroded sky in both calibrated cameras, >=30 pixels. Bilinear. Signed gap right minus front. Sky lacks LiDAR.'),
        stats={},sky_pairs={},rows={},pair_rows=[])
    for i in HELD:
        data={k:source(V[i,k]) for k in CAM}
        pred=[{k:luma(cv2.imread(str(src[i,c]),-1)) for k,c in CAM.items()} for src in sources]
        for k,j,name in [(3,1,'R_to_F'),(1,3,'F_to_R'),(2,1,'L_to_F'),(1,2,'F_to_L')]:
            for kind in ('sky','road'):
                key=name+'_'+kind
                rows=result['rows'].setdefault(key,[])
                r=strips(i,k,j,data,kind,[v[k] for v in pred])
                if r:rows.append(r)
        pair=sky_pairs(i,data,pred)
        if pair:result['pair_rows'].append(pair)
    for key,rows in result['rows'].items():
        st=summary(rows);result['stats'][key]=st
        print(key,{k:st.get(k) for k in ('n','x_p10_50_90','boundary','signed_effect','peak_offset_models_p10_50_90','abs_boundary','abs_control')})
    pairs=result['pair_rows']
    if pairs:
        sky=dict(times=len(pairs),n=sum(p['n'] for p in pairs),**{key:mean(pairs,key) for key in ('signed','mae','residual')})
        common=sorted(set(v['raw'] for v in pairs)&set(v['raw'] for v in result['rows']['R_to_F_sky']))
        a=np.stack([r['mae'] for r in pairs if r['raw'] in common])
        b=np.stack([r['signed_effect'] for r in result['rows']['R_to_F_sky'] if r['raw'] in common])
        sky.update(intersection=len(common),lower_with_positive_intraview=((a[:,1:]<a[:,:1])&(b[:,1:]>0)).sum(0).tolist())
        result['sky_pairs']=sky;print('Sky rays',sky)
    return result
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--other',type=Path)
    ap.add_argument('--out',type=Path)
    args=ap.parse_args()
    result=run(args.other)
    out=args.out or HERE/('paired.json' if args.other else 'baseline.json')
    out.write_text(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n')

