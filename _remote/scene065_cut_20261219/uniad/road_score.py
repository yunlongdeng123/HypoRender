"""Evaluate logged observations after model exit, without access to the inference model."""
from pathlib import Path
import sys,gzip,numpy as np,json,hashlib
U=Path(__file__).resolve().parent
J=U.parent.parent
sys.path.insert(0,str(U.parent))
import world

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())

def matches(s,i,rec,frames,views,aliases):
    T=s.poses[i]
    R=T[:2,:2]@np.array([[0.,1.],[-1.,0.]])
    xy={k:(np.array(v[:2])-T[:2,3])@R for k,v in s.log[i].items() if k!='ego' and s.dims[i][k][0]>2.}
    ret={}
    f=frames[i]
    for key in ('a9','a17'):
        target=next(b for b in f['boxes'] if b['track_id']==aliases[key])
        xyz=np.array(target['xyz'])+f['map_offset']
        cams=[]
        for item in views[i]:
            K=np.array(item['K']);K[:2,2]-=.5
            M=np.array(item['T_source_world_from_camera'])
            M[:3,3]+=f['map_offset']
            p=K@np.linalg.solve(M,np.r_[xyz,1])[:3]
            if p[2]>0 and 0<=p[0]/p[2]<480 and 0<=p[1]/p[2]<320:cams.append(item['camera'])
        found=[]
        for b in rec['tracks']:
            if b['label']!=0 or b['score']<.3:continue
            point=np.asarray(b['box'][:2])
            closest=min(xy,key=lambda k:np.linalg.norm(xy[k]-point))
            distance=float(np.linalg.norm(xy[key]-point))
            if closest==key and distance<=2.5:
                found.append(dict(score=b['score'],id=b['id'],d_m=distance,xy=point.tolist()))
        ret[key]=dict(gt=xy[key].tolist(),center_cams=cams,near=bool(cams and np.linalg.norm(xy[key])<=25),
                      match=max(found,key=lambda x:x['score'],default=None))
    return ret

def main():
    rawpath=U/'road_pair_raw.json'
    r=read(rawpath)
    sc=world.Scene()
    assets=J/'hugsim_alignment_20261206/data/physics/map_tracks.json.gz'
    frames=json.loads(gzip.decompress(assets.read_bytes()))['frames']
    cameras=read(J/'S1_full_scene_retrain_20261206/prepared/views.json')
    views={i:[m for m in cameras if m['raw']==i] for i in range(0,96,5)}
    aliases=read(J/'scene065_edit_20261213/metric/candidates.json')['aliases']
    rows=[]
    for a,b in zip(r['actual'],r['native']):
        i=a['raw']
        assert b['raw']==i and a['speed']==b['speed'] and a['pose_check']==b['pose_check']
        v=a['speed']
        tb=min(.5,v/6.)
        low,high=v*tb-3*tb**2,.5*v+.5*2.5*.5**2
        ego=sc.poses[i];future=(sc.poses[i+5:i+31:5,:3,3]-ego[:3,3])@ego[:3,:3]
        goal=np.stack([-future[:,1],future[:,0]],axis=1)
        row=dict(raw=i,v=v,range_05=[low,high],logged_future=goal.tolist(),pose_error=a['pose_check']['max_error'])
        for k,p in [('actual',a),('native',b)]:
            y=np.array(p['plan'])
            errors=np.linalg.norm(goal-y,axis=-1)
            row[k]=dict(plan=y.tolist(),bgr=p['bgr_sha256'],short=max(low-y[0,1],0.),long=max(y[0,1]-high,0.),
                first_error=errors[0],ade=errors.mean(),final=errors[-1],matches=matches(sc,i,p,frames,views,aliases))
        row['paired_l2']=np.linalg.norm(np.subtract(a['plan'],b['plan']),axis=-1).tolist()
        rows.append(row)
    assert [x['raw'] for x in rows]==list(range(0,96,5))
    evalrows=rows[2:]
    summary={}
    for k in ('actual','native'):
        subset=[x[k] for x in evalrows]
        stats=dict(n=len(subset),short_raw=[x['raw'] for x in evalrows if x[k]['short']>0],
            long_raw=[x['raw'] for x in evalrows if x[k]['long']>0],
            first_error_mean=np.mean([x['first_error'] for x in subset]),ade_mean=np.mean([x['ade'] for x in subset]),
            final_mean=np.mean([x['final'] for x in subset]),peak_reserved_MiB=max(x['reserved_MiB'] for x in r[k]))
        for key in ('a9','a17'):
            items=[(x['raw'],x[k]['matches'][key]) for x in evalrows]
            stats[key]=dict(near_raw=[i for i,j in items if j['near']],near_matched=[i for i,j in items if j['near'] and j['match']],
                            any_matched=[i for i,j in items if j['match']])
        summary[k]=stats
    summary['paired_l2_mean']=np.mean([x['paired_l2'] for x in evalrows],axis=0).tolist()
    out=dict(mode='logged ego, 2Hz paired, independent resets, offline only',warmup=[0,5],eval_raw=[10,95,5],
        gate='straight-line displacement 0.5s, [-6,+2.5]m/s², zero speed floor; separate necessary bounds, no jerk',
        matching='nearest alias vehicle length>2m, class 0, score>=.3, planar center error<=2.5m; near if <=25m and 3D center projects in triplet, no occlusion test',
        code_sha=sha(Path(__file__)),source_sha=sha(rawpath),inference_sha=r['script_sha'],weight=r['init']['weight'],
        forward_count=40,metadata=r['inputs'],summary=summary,rows=rows)
    (U/'road_pair.json').write_text(json.dumps(out,allow_nan=False))
    print(json.dumps(summary))
    print('raw010',rows[2]['actual']['plan'][0],rows[2]['native']['plan'][0],rows[2]['range_05'])
if __name__=='__main__':main()
