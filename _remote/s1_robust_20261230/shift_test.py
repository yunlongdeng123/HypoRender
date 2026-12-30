"""Offline directional control. Evaluate a pre-specified motion correction on fixed pixels.
No optimisation, no corrected output used as reconstruction, no fitted GT parameters.
"""
import sys,math,json,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cross_view import e,np,cv2,s,sources,frame,HERE,Q,COMMON
import trajectory as tr
from collections import Counter
def arrays():
    views={(v['raw'],v['camera']):v for v in e.read(tr.R/'views.json')}
    roster=e.read(tr.R/'evidence/actor_roster.json')
    frames=e.read(tr.FRAME)
    act=e.read(tr.R/'config_C.json')['dynamic_actor_ids']
    m={roster[str(a)]:act.index(a) for a in act}
    time=np.full((199,16),np.nan)
    pos=np.full((199,16,3),np.nan)
    for i,f in enumerate(frames):
        E=np.array(f['T_world_from_ego'])
        for b in f['objects']:
            if b['track_id'] not in m:continue
            j=m[b['track_id']]
            x,y,z=b['center_vehicle']
            pos[i,j]=(E@[x,y,z,1])[:3]
            time[i,j]=(f['timestamp_us']-frames[0]['timestamp_us'])*1e-6+.1*(.5-np.arctan2(y,x)/(2*np.pi))
    return views,act,time,pos,frames[0]['timestamp_us']
def propose(index,view,raw,j):
    _,_,time,pos,epoch=index
    t=(view['timestamp_s']*1e6-epoch)*1e-6
    k=raw+1 if t>=time[raw,j] else raw-1
    if not 0<=k<199 or raw==198 or not np.isfinite(time[[raw,k,raw+1],j]).all():return
    w=(t-time[raw,j])/(time[k,j]-time[raw,j])
    if not 0<=w<=1:return
    u=(view['model_timestamp']+1.98)/.02-raw
    assert 0<=u<1
    p=pos[raw,j]
    b=p+u*(pos[raw+1,j]-p)
    q=p+w*(pos[k,j]-p)
    M=np.array(view['T_source_world_from_camera'])
    M[2,3]-=offsets[raw]
    p2=((np.array([b,q])-M[:3,3])@M[:3,:3])@np.array(view['K']).T
    if np.min(p2[:,2])<=0:return
    xy=2*p2[:,:2]/p2[:,2:]
    sp=np.linalg.norm(pos[k,j,:2]-p[:2])/abs(time[k,j]-time[raw,j])
    return xy[1]-xy[0],sp
offsets=e.read(tr.R/'inputs/s1_dz.json')['dz_m']
def run():
    scene,src=sources()
    index=arrays()
    assert [f'a{i}' for i in COMMON]==e.read(HERE/'common.json')['mapping']['common']
    rows=[];counts=Counter()
    for i,c in e.ALL:
        im=None;cam=e.CAMS.index(c)
        for r,cut,body,core in s.regions(scene,(i,c)):
            a=int(r['actor'][1:])
            if a not in COMMON or r['pixels_480']<128:continue
            counts['eligible']+=1
            v=propose(index,index[0][i,c],i,index[1].index(a+1))
            if v is None:counts['unsupported']+=1;continue
            delta,sp=v
            dx,dy=np.rint(delta).astype(int)
            y,x=np.where(body);y+=cut[0].start;x+=cut[1].start
            h,w=scene['valid'][c].shape
            valid=(x>=abs(dx))&(x<w-abs(dx))&(y>=abs(dy))&(y<h-abs(dy))
            y,x=y[valid],x[valid]
            valid=scene['valid'][c][y-dy,x-dx]&scene['valid'][c][y+dy,x+dx]
            if not valid.any():counts['empty']+=1;continue
            y,x=y[valid],x[valid]
            if im is None:im=frame(scene,{'I10':src['I10']},(i,c))
            gt=im['real'][y,x].astype(np.float32)
            def diff(sign):
                return float(np.abs(im['I10'][y-sign*dy,x-sign*dx]-gt).mean(dtype=np.float64))
            vals=[diff(sign) for sign in (0,1,-1)]
            rows.append(dict(raw=i,cam=cam,actor=r['actor'],speed=float(sp),shift=delta.tolist(),nonzero=bool(dx or dy),n=len(y),mae=vals))
        if not cam and i%50==0:print(i,len(rows),flush=True)
    assert counts['eligible']==2079==len(rows)+counts['unsupported']+counts['empty']
    d=dict(script=e.sha(Path(__file__)),inputs=[e.sha(p) for p in (tr.FRAME,tr.R/'views.json',tr.R/'inputs/s1_dz.json',HERE/'common.json')],
           counts=counts,rows=rows)
    (Q/'shift_raw.json').write_text(json.dumps(d,allow_nan=False))
def summarize():
    file=Q/'shift_raw.json'
    doc=e.read(file);rows=doc.pop('rows')
    assert e.sha(Path(__file__))==doc['script']
    def group(v):
        if not v:return dict(n=0)
        m=np.array([r['mae'] for r in v])
        return dict(n=len(v),pixels=sum(r['n'] for r in v),nonzero=sum(r['nonzero'] for r in v),
            shift_p50_px=float(np.median([np.linalg.norm(r['shift']) for r in v])),
            mae=m.mean(axis=0).tolist(),better=int((m[:,1]<m[:,0]).sum()),worse=int((m[:,1]>m[:,0]).sum()))
    def parts(v):
        nz=[r for r in v if r['nonzero']]
        return dict(all=group(v),nonzero=group(nz),fast=group([r for r in v if r['speed']>=4]),
            cameras=[group([r for r in nz if r['cam']==k]) for k in range(3)])
    out=dict(doc,sha256=e.sha(file),all=parts(rows),by_actor={f'a{a}':parts([r for r in rows if r['actor']==f'a{a}']) for a in COMMON},
        protocol='RGB MAE, 8-bit. Equal weight per observation. Order: original, projected scan-time correction, opposite. Round to integer pixels, common valid body, no interpolation. Pose exposure only. No rotation, readout or retraining. Speed is XY finite difference. Nonzero and fast summaries conditional.')
    print(out['all'])
    (HERE/'shift_test.json').write_text(json.dumps(out,allow_nan=False,indent=1)+'\n')
if __name__=='__main__':
    run();summarize()
