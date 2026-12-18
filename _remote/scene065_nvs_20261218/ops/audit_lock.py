"""Four independent frames from the delivered pulse; unchanged 35K, no new diffusion."""
from pathlib import Path
import sys,json,hashlib
import cv2 as cv
import numpy as np
from PIL import Image
from pose_lock import lock,grey
J=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(J/'recondreamer'))
import support as s
from s1_stream import digest,require,load_json
P=s.CASE
G=P.parent/'full_guard01'
cv.setNumThreads(1)
cv.setRNGSeed(0)

def match(a,b,p):
    x,y=p; k=7; u=max(0,x-80-k);v=max(23,y-36-k)
    t=a[y-k:y+k+1,x-k:x+k+1];sp=b[v:min(298,y+36+k+1),u:x+80+k+1]
    if t.shape!=(15,15) or min(sp.shape)<15 or np.std(t)<7:return
    m=cv.matchTemplate(sp,t,cv.TM_CCOEFF_NORMED)
    _,peak,_,(xx,yy)=cv.minMaxLoc(m)
    if peak<.76:return
    m[max(0,yy-4):yy+5,max(0,xx-4):xx+5]=-1
    if peak-m.max()<.05:return
    return np.array([u+xx+k,v+yy+k])

def collect(a,images,z,K,D,blocked,exclude,i):
    runs={k:{} for k in images}
    mask=cv.dilate(blocked.astype('uint8'),np.ones((15,15),'uint8'))
    veto=cv.dilate(exclude.astype('uint8'),np.ones((15,15),'uint8'))
    for x,y in cv.goodFeaturesToTrack(a,650,.002,7,blockSize=5).astype(int)[:,0]:
        if not 7<=x<473 or not 30<=y<291 or mask[y,x]:continue
        zz=z[y-2:y+3,x-2:x+3];zz=zz[(zz>2)&(zz<65)]
        if len(zz)<3 or np.ptp(zz)>.07*np.median(zz):continue
        p=np.array([x,y]);pt=np.linalg.solve(K,[x,y,1])*np.median(zz)
        q0=K@(pt-D);q0=q0[:2]/q0[2]
        if not 7<=q0[0]<473 or not 30<=q0[1]<291 or veto[round(q0[1]),round(q0[0])]:continue
        scale=np.array([832/480,555/320]);pred=(q0-p)*scale
        if np.linalg.norm(pred)<2:continue
        for key,b in images.items():
            q=match(a,b,p)
            if q is None or veto[q[1],q[0]]:continue
            pp=match(b,a,q)
            if pp is None or np.linalg.norm(p-pp)>1.5:continue
            obs=(q-p)*scale
            runs[key][i,int(x),int(y)]=[np.linalg.norm(obs-pred),obs@pred/(pred@pred),*pred,*obs]
    return runs

def compare(runs,keys):
    joint=sorted(set.intersection(*(set(runs[k]) for k in keys)))
    out=dict(n=len(joint),frames=sorted(set(p[0] for p in joint)),stages={})
    for k in keys:
        if not joint:break
        t=np.array([runs[k][j] for j in joint])
        out['stages'][k]=dict(ratio=round(float(np.median(t[:,1])),4),
               median_px=round(float(np.median(t[:,0])),3),p90_px=round(float(np.percentile(t[:,0],90)),3))
    return out

def metrics(runs):
    return dict(independent={k:len(v) for k,v in runs.items()},
                stages=compare(runs,['condition','source','recam','final']),
                source=compare(runs,['condition','source','source_lock']),
                after=compare(runs,['condition','final','final_lock']))

def evaluate(scene,c,i,dest):
    index,ticks,plan,_=scene
    support,_=s.fuse(*scene,i,c)
    v=index[i,c];K,T=s.camera(index,ticks,i,c,0)
    D=T[:3,:3].T@np.asarray(plan[i]['ego_delta_map_m'])
    original=s.veto_mask(ticks[i],K,T,v['exposure_offset_ms']*.001)[0]
    def file(key):
        return s.pinned(Path(v[key]),v['input_sha256'][key])
    a=cv.imread(str(file('image')),0)
    with np.load(file('depth')) as data:z=data['depth']
    original|=cv.imread(str(file('instance')),-1)>0
    pair=load_json((G if c=='front_right' else P)/'tri'/c/'0/pair.json')
    row=pair['rows'][i]
    require(pair['case']=='right10' and pair['checkpoint_sha256']==s.MODEL and
            row['raw']==i and row['camera']==c and pair['plan_sha256']==digest(P/'plan.json'),'pair')
    recam=load_json(G/f'outputs/right10/{c}.json')['rows'][i]
    final=load_json(G/f'tri/joint01/{c}/frames.json')['rows'][i]
    require(recam['raw']==final['raw']==i,'timestamp')
    inputs=dict(condition=row['condition'],source=row['source'],recam=recam,final=final)
    images={k:cv.imread(str(s.pinned(Path(v['path']),v['sha256']))) for k,v in inputs.items()}
    def crop(x):
        return cv.resize(x,(832,555),interpolation=cv.INTER_NEAREST_EXACT)[38:518]
    protected=crop(support['forbid'].astype('uint8'))>0
    depths=crop(support['z_m'].astype('f'))
    data=dict(raw=i,camera=c,shift=plan[i]['ego_right_m'],sha256={k:v['sha256'] for k,v in inputs.items()})
    for name in ['source','final']:
        fixed,stats=lock(images['condition'],images[name],protected,depths)
        k=name+'_lock';images[k]=fixed
        dst=dest/c/k/f'raw{i:03}.png'
        dst.parent.mkdir(exist_ok=True,parents=True)
        if not dst.exists():
            require(cv.imwrite(str(dst),fixed,[cv.IMWRITE_PNG_COMPRESSION,2]),'write')
        require(np.array_equal(cv.imread(str(dst)),fixed),'immutable candidate')
        data[k]=dict(stats,path=str(dst),sha256=digest(dst))
    y,x=np.indices(z.shape,dtype='f')
    b={k:cv.remap(grey(m),(x+.5)*832/480-.5,(y+.5)*555/320-38.5,cv.INTER_LINEAR)
           for k,m in images.items()}
    matches=collect(a,b,z,K,D,original,support['forbid'],i)
    return data,matches

def main():
    scene=s.geometry()
    code={p.name:digest(p) for p in [Path(__file__),J/'ops/pose_lock.py',J/'recondreamer/support.py',J/'recondreamer/s1_stream.py']}
    run=hashlib.sha256(json.dumps(code,sort_keys=True).encode()).hexdigest()[:12]
    dest=J/'screen'/run
    result=dict(checkpoint=s.MODEL,case='right10',code=code,root=str(dest),rows=[],pooled={},
             scope='CPU sparse matched displacement, offline. No new generation. Dynamic regions locked. Not a release.',release=False)
    for c in s.CAMS:
        runs={}
        for i in s.FOUR:
            data,matches=evaluate(scene,c,i,dest)
            for k,v in matches.items():runs.setdefault(k,{}).update(v)
            data.update(metrics(matches));result['rows'].append(data)
            print(c,i,data['after'],flush=True)
        result['pooled'][c]=metrics(runs)
    out=dest/'four.json'
    if out.exists():require(load_json(out)==result,'changed proof')
    else:out.write_text(json.dumps(result,allow_nan=False,sort_keys=True)+'\n')
    print(out,digest(out))
if __name__=='__main__':main()
