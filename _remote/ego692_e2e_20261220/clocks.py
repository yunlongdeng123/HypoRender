"""Waymo Frame.timestamp_micros is the scan START. Recover the pose time."""
from score import BASE,DATA,scene
from read_scene import frames,digest
import numpy as np
import json

def main():
    data,rows,p,t,s=scene(DATA/'t692')
    src=BASE/'scene.tfrecord'
    assert digest(src)==data['sha256']
    times=[]
    for k,m in enumerate(frames(src)):
        front=next(c for c in m.images if c.name==1)
        assert m.timestamp_micros==rows[k]['us']
        assert np.array_equal(front.pose.transform,m.pose.transform)
        times.append(front.pose_timestamp-rows[0]['us']*1e-6)
    assert len(times)==198 and min(np.diff(times))>.09
    err=[]
    for path in sorted((BASE/'full').glob('raw*.json')):
        b=json.loads(path.read_bytes())
        i=b['raw']
        now=b['state']['current_timestamp']-rows[0]['us']*1e-6
        assert abs(now-times[i]-b['age_s']['FRONT'])<1e-6
        err.append(np.linalg.norm([np.interp(now,t,pos)-x for pos,x in zip(p.T,b['state']['ego_pos'])]))
    err2=[]
    for path in sorted((BASE/'full').glob('raw*.json')):
        b=json.loads(path.read_bytes())
        now=b['state']['current_timestamp']-rows[0]['us']*1e-6
        err2.append(np.linalg.norm([np.interp(now,times,pos)-x for pos,x in zip(p.T,b['state']['ego_pos'])]))
    info=dict(frame_pose_equals_front=len(times),source=data['sha256'],front_s=times,
              max_position_error_m=max(err2),max_using_scan_start_m=max(err),
              offset_from_scan_start_ms=[min(times-t)*1e3,max(times-t)*1e3])
    (BASE/'clocks.json').write_text(json.dumps(info,indent=2))
    print(len(times),len(err),max(err),max(err2))
if __name__=='__main__':main()
