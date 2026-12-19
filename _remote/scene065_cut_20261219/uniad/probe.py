"""Generate isolated single-state requests using the GPU-rendered sensor probes."""
from pathlib import Path
import sys,json
U=Path(__file__).resolve().parent
sys.path.insert(0,str(U.parent))
from world import Scene

def query(sc,i):
    src=U.parent/'probe/first'/f'raw{i:03d}'/'sensor.json'
    rec=json.loads(src.read_bytes())
    assert rec['raw']==i and rec['ok'] and rec['checkpoint'].startswith('1430ef8b')
    T=sc.rear(i,rec['actors']['ego'])
    v,r=sc.motion(i)
    views={k:{f:d[f] for f in ('K','path','T_map_camera')} for k,d in rec['views'].items()}
    return dict(op='step',raw=i,views=views,T_map_ego=T.tolist(),speed=v,yaw_rate=r,timestamp=sc.t[i])
if __name__=='__main__':
    scene=Scene()
    for i in [10,28,35,45,10]:
        print(json.dumps(dict(op='reset',token='single-'+str(i))))
        print(json.dumps(query(scene,i)))
