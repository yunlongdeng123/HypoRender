"""Scene 065 temporal evidence. CPU-only. No target scan or image annotations as seeds.
Run mask_fields.py --write to cache per-view proposals under masks/fields.
"""
import os,sys,hashlib,json,shutil,io,resource
from pathlib import Path
from functools import lru_cache
from collections import Counter
HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'s1_mask_roster_20261230'
sys.path[:0]=[str(HERE),str(BASE),str(HERE.parents[1])]
if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise RuntimeError('CPU with assertions required')
import laser as la
import projection_guard as pg
import train_labels as tl
from laser import np,cv2,c,ACT,CAMS,TAGS,read,sha,W,M,F
import motion_proj.hyporender.instance_quality as iq
DEST=W/HERE.name/'masks'
E=DEST/'fields'
IDX=read(M/'laser/index.json')
V=la.views()
FR=read(c.D/'frames.json')
CA=read(c.D/'calibration.json')
RAW={(v['raw'],v['camera']):v for v in read(c.D/'views.json')}
TRACK={}
for i,r in enumerate(FR):
    for o in r['objects']:
        if o['type']==1: TRACK.setdefault(TAGS[o['track_id']],{})[i]=o
assert len(TRACK)==29 and len(V)==len(RAW)==597
assert not iq.check_views(V.values(),range(199),CAMS,{a:t for t,a in TAGS.items() if a in ACT})
assert IDX['source']==sha(BASE/'laser.py') and IDX['views']==la.CFG['front3_views_sha256']
assert all(sha(Path(k))==h for k,h in IDX['inputs'].items())
OK=tl.coverage
SHAPE=(320,480)
XY=tl.calibration()[0]
U=np.indices(SHAPE,'f')[::-1].transpose(1,2,0).copy()
K=np.array(CA[CAMS[0]]['K'])
NATIVE=tuple(cv2.undistortPoints(U.reshape(-1,1,2),K,np.array(CA[CAMS[0]]['source_distortion']),P=K).reshape(*SHAPE,2).transpose(2,0,1))
def remap(im,xy=XY,fill=255):
    return cv2.remap(im,*xy,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=fill)
def resources():
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    free=min(shutil.disk_usage(s).free for s in ('/',HERE,DEST))
    assert rss<1_880_000_000 and free>14e9
    return dict(rss_peak=rss,free=free)
def write_once(f,data):
    if f.exists():
        assert f.read_bytes()==data,('frozen output mismatch',f)
    else:
        tmp=f.with_suffix('.part'+str(os.getpid()))
        with tmp.open('xb') as b:b.write(data)
        os.link(tmp,f)
        tmp.unlink()
    return sha(f)
def report(f,doc):
    return write_once(f,(json.dumps(doc,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n').encode())
def arrays(f,arr):
    z=io.BytesIO()
    np.savez_compressed(z,**arr)
    return write_once(f,z.getvalue())
def name(i,k):
    return f'{i:03}_{k}.npz'
@lru_cache(8)
def observed(j):
    # Deduplicate returns visible in multiple cameras. All 29 vehicle tracks compete.
    cloud=np.fromfile(c.B/f'velodyne/0065{j:03}.bin',dtype='<f4').reshape(-1,6)[:,:3]
    owner=np.zeros(len(cloud),'B')
    for k in range(3):
        p=la.path(j,k)
        assert sha(p)==IDX['files'][p.name]
        with np.load(p,allow_pickle=False) as f:
            a,b=f['ev_id'],f['ev_track']
            assert np.all((owner[a]==0)|(owner[a]==b))
            owner[a]=b
    return {int(a):c.local_points(cloud[owner==a],TRACK[a][j]) for a in np.unique(owner) if a}
def screen(i,v,neighbors):
    # Motion compensation to camera exposure. At equal depth competing returns abstain.
    t=np.array(v['T_world_from_camera'])
    K=np.array(v['K'])
    poses={}
    for a,track in TRACK.items():
        if i not in track:continue
        rot,ctr=c.exposure(FR,track,i,v['timestamp_s']) if i+1 in track else c.pose(FR[i],track[i])
        poses[a]=rot.T@t[:3,:3],(ctr-t[:3,3])@t[:3,:3]
    out=[]
    for j in neighbors:
        assert 0<abs(j-i)<=3
        cells=[];labels=[];depth=[]
        for a,local in observed(j).items():
            if a not in poses:continue
            rot,ctr=poses[a]
            pt=local@rot+ctr
            pt=pt[(pt[:,2]>.5)&(pt[:,2]<80)]
            if not len(pt):continue
            uv=pt@K.T
            x,y,ok=c.xy_indices(uv[:,:2]/uv[:,2:])
            if not ok.any():continue
            cells.append(y[ok]*480+x[ok]);labels.append(np.full(ok.sum(),a,'B'));depth.append(pt[ok,2])
        if not cells:continue
        cells,labels,depth=map(np.concatenate,(cells,labels,depth))
        Z=np.full(SHAPE,np.inf,'f')
        np.minimum.at(Z.ravel(),cells,depth)
        pos=(depth<Z.ravel()[cells]+.10)&(depth<=cv2.erode(Z,c.K3).ravel()[cells]+.15+.025*depth)
        cells,labels=cells[pos],labels[pos]
        low=np.full(SHAPE,255,'B');high=np.zeros(SHAPE,'B')
        np.minimum.at(low.ravel(),cells,labels);np.maximum.at(high.ravel(),cells,labels)
        high[low!=high]=0
        out.append(high)
    return out
KERNELS=[np.uint8(np.fromfunction(lambda y,x:(y-r)**2+(x-r)**2<=r*r,(2*r+1,)*2)) for r in (1,2,3)]
def proposals(layers,planes,sem,valid,prior):
    g=pg.resolve(layers,ACT,valid=valid,semantic=sem)
    # Keep votes only in the exposure-corrected OBB's feasible footprint.
    # Every source scan contributes at most once per actor per pixel.
    entries=[]
    inactive=np.zeros(SHAPE,bool)
    feasible=np.zeros_like(inactive)
    for a,sl,raster,z,vehicle in layers:
        hits=raster|np.isfinite(z)
        if not vehicle or not OK[a]:
            inactive[sl]|=hits
        elif prior is not None:
            feasible[sl]|=hits&(prior[sl]==a)
        if not vehicle:continue
        x=np.zeros(hits.shape,'B');n=x.copy();score=x.copy()
        for p in planes:
            h=(p[sl]==a).astype('B')
            if not h.any():continue
            x+=h
            d1,d2,d3=(cv2.dilate(h,kk) for kk in KERNELS)
            n+=d3
            score+=3*h+2*d1+d2+d3
        score[~hits]=0
        if score.any():entries.append((a,sl,score,n,x))
    return g,inactive,feasible,entries
def reduce_votes(entries):
    win=np.zeros(SHAPE,'B')
    top=win.copy();second=win.copy();votes=win.copy();exact=win.copy()
    for a,sl,score,n,x in entries:
        best=top[sl];other=second[sl]
        lead=score>best
        other[:]=np.maximum(other,np.minimum(best,score))
        best[lead]=score[lead];win[sl][lead]=a;votes[sl][lead]=n[lead];exact[sl][lead]=x[lead]
    tie=top==second
    win[tie]=votes[tie]=exact[tie]=0
    return dict(win=win,top=top,second=second,votes=votes,exact=exact)
def fields(i,k,prior=None):
    row=V[i,CAMS[k]];v=RAW[i,CAMS[k]]
    assert row['K']==v['K'] and row['timestamp_s']==v['timestamp_s']
    _,sem,valid,_,_=tl.read_masks(row)
    layers=pg.layers_for(FR[i],FR[i+1] if i<198 else None,v,TAGS)
    planes=screen(i,v,[j for j in range(max(i-3,0),min(199,i+4)) if i!=j])
    g,inactive,feasible,entries=proposals(layers,planes,sem,valid,prior)
    result=reduce_votes(entries)
    # Full-grid regression on all vote layers. No old side label is an input.
    rng=np.random.default_rng(650000+i*3+k)
    for var in [entries[::-1],[entries[q] for q in rng.permutation(len(entries))]]:
        check=reduce_votes(var)
        assert all(np.array_equal(u,check[f]) for f,u in result.items())
    for var in [layers[::-1],[layers[q] for q in rng.permutation(len(layers))]]:
        check=pg.resolve(var,ACT,valid=valid,semantic=sem)
        assert all(np.array_equal(u,check[f]) for f,u in g.items())
    return dict(**result,solo=g['labels'],conflict=g['conflict'],inactive=inactive,feasible=feasible,covered=g['covered'])
def main():
    assert sys.argv[1:]==['--write']
    resources()
    E.mkdir(exist_ok=True)
    files={};h=hashlib.sha256();scans=hashlib.sha256()
    for i in range(199):
        scans.update((c.B/f'velodyne/0065{i:03}.bin').read_bytes())
        native,dyn=tl.front(i,tl.FULL,h)
        for k in range(3):
            f=E/name(i,k)
            files[f.name]=arrays(f,fields(i,k,remap(native) if not k else None))
        if i%30==0:print('MASK FIELDS',i,resources(),flush=True)
    assert scans.hexdigest()==IDX['scans']
    print('EVIDENCE',report(E/'index.json',dict(files=files,source=sha(Path(__file__)),projection=sha(BASE/'projection_guard.py'),
            front=h.hexdigest(),laser=sha(M/'laser/index.json'),views=597,order=['normal','reverse','seeded permutation'],
            scan_sha256=scans.hexdigest(),target_indices_used_as_seeds=0)),flush=True)
if __name__=='__main__':main()
