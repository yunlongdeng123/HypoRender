"""Lightweight browser readout for the fixed trajectory. Run after benchmark.py."""
from pathlib import Path
import json,math
import numpy as np
import cv2
import benchmark as b
D,J=b.D,b.J
def fmt(a):return np.round(a,4).tolist()
def corners(x,y,l,w,rad):
    return np.array([[l,w],[l,-w],[-l,-w],[-l,w]])*.5@b.world.rot(rad).T+[x,y]
def projected(box,f):
    x,y,z,l,w,h,theta=box[:7]
    xy=corners(x,y,l,w,theta)
    xyz=np.c_[np.tile(xy,(2,1)),z+np.repeat([-.5,.5],4)*h,np.ones(8)]
    ref=np.array([[0,1,0,0],[-1,0,0,0],[0,0,1,1.8],[0,0,0,1.]])
    rig=f['rig']['front']
    q=np.linalg.inv(rig['T_map_camera'])@f['T_map_ego']@ref@xyz.T
    p=np.array(rig['K'])@q[:3]
    b.require(p[2].min()>.01,'behind camera')
    return dict(bev=fmt(xy),pixels=fmt((p[:2]/p[2]).T))
def occ(variant,n):
    p=D/f'stp3/cpu_stream_{variant}_{n}.json'
    if not p.is_file() or not b.read(p)['ok']:return {}
    a=b.read(p)
    s=b.read(p.with_name(p.stem+'_score.json'))
    assert s['sha256']==b.sha(p)
    components=b.read(p.with_name(p.stem+'_components.json'))
    assert components['sha256']==s['sha256']
    matched={r['raw']:r['components'] for r in components['steps']}
    out={}
    for step,summary in zip(a['steps'],s['steps']):
        raw=step['raw']
        assert raw==summary['raw']
        fp=D/'stp3'/step['path']
        assert b.sha(fp)==step['sha256']
        with np.load(fp,allow_pickle=False) as z:
            car=z['vehicle']
        # Only vector outlines of predicted components intersecting this local review area.
        items=[]
        nc,labels,stats,centers=cv2.connectedComponentsWithStats(car.astype('uint8'),8)
        for i in range(1,nc):
            x,y=centers[i]
            if abs(49.75-.5*x)>7 or not (0<y*.5-49.75<31):continue
            hull=cv2.convexHull(np.stack(np.where(labels==i),axis=1).astype(np.int32)).reshape(-1,2)
            items.append(dict(center=fmt([49.75-.5*x,.5*y-49.75]),cells=int(stats[i,4]),
                         hull=fmt(np.c_[49.75-.5*hull[:,1],.5*hull[:,0]-49.75])))
        out[raw]=dict(shift=matched[raw][0]['offset_m'][0] if len(matched[raw])==1 else None,vehicle=summary['vehicle_hit'],total=summary['total'],regions=items,
                      near=summary['near_1m_vehicle_rate'],peak=summary['peak_vehicle_p'])
    return out
def main():
    cv2.setNumThreads(1)
    idx=b.read(D/'inputs.json')
    sc=b.world.Scene()
    root=J/idx['case']
    states=b.read(root/'rollout.json')['states']
    scores=b.read(D/'scores_cpu.json')
    assert scores['index']==b.sha(D/'inputs.json') and scores['code']==b.sha(D/'benchmark.py')
    sp=scores['new']['sparsedrive']['actual']
    assert b.sha(D/sp['source'])==sp['sha256']
    steps=b.read(D/sp['source'])['steps']
    video=root.parent/'export/diff115_L1.mp4'
    assert b.sha(video)=='0d47d283f5a93b78ce29e817b03b1337c550a7db67654ff9c03ead92da3d4085'
    original=b.read(J/'trackwhy/gpu_recam.json')
    short=occ('actual_3','probe')
    series=occ('actual_3','sequence')
    black=occ('actual_6','probe')
    if series:
        assert len(series)==18 and all(series[i]==short[i] for i in short)
    rows=[]
    for f,g,u,d in zip(idx['frames'],original['steps'],scores['uniad_archived']['actual']['frames'],steps):
        i=f['raw']; r=states[i]
        assert i==g['raw']==u['raw']==d['raw']
        a,bx,c=r['actors']['a17']
        T=np.array(f['T_map_ego'])
        ly,lx=sc.dims[i]['a17'][:2]
        gt=(corners(a,bx,ly,lx,c)-T[:2,3])@T[:2,:2]@np.array([[0.,1.],[-1.,0.]])
        p=sp['frames'][i//5]
        track,=[t for t in d['tracks'] if t['id']==p['id'] and t['label']==0 and abs(t['score']-p['score'])<1e-5]
        assert np.isclose(np.linalg.norm(gt.mean(axis=0)-track['box'][:2]),p['error_m'],atol=.0001)
        row=dict(raw=i,truth=fmt(gt),speed=round(r['speed'],3),gap=round(r['gap_m'],2),
            query=fmt(g['id0']['xy']) if g['id0'] else None,uni=u,sparse=p,cube=projected(track['box'],f),
            occ=series.get(i,short.get(i)),black_occ=black.get(i))
        for arm in ['actual','probe']:
            v=scores['new'].get('vad',{}).get(arm)
            if not v:continue
            val=next((t for t in v['frames'] if t['raw']==i),None)
            if val is None:continue
            row['vad_'+arm]=val
            if val['nearest_xy'] is not None:
                row['vad_'+arm+'_xy']=val['nearest_xy']
        rows.append(row)
    assert len(rows)==20
    a=b.read(D/'assoc.json')
    info=dict(rows=rows,video=b.sha(video),assoc={k:a['cases'][k] for k in ['actual','native','clean','nine']},
        coverage=dict(stp3=len(series or short),black=len(black)),reports={k:{n:{'all':s['all'],'late':s['late'],'r75':next(r for r in s['frames'] if r['raw']==75),'equal':s.get('prefix_equal_to_raw070')} for n,s in v.items()} for k,v in scores['new'].items()},
        baseline=scores['uniad_archived']['actual']['all'],leaderboard=b.read(D/'leaderboard.json'),
        qwen=scores['uniad_archived']['nine075'],rear=b.read(D/'stp3/paired.json')['steps'])
    (D/'tracker_view.js').write_text('const RUN='+json.dumps(info,allow_nan=False,separators=(',',':'))+';\n')
    print(len(rows),rows[15]['cube'],info['coverage'])
if __name__=='__main__':main()
