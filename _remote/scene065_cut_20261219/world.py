"""Scene 065 experiment: the world owns poses; the model never receives actors."""
import gzip, hashlib, json, math
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
JOB=ROOT.parent
TRACK='e211065e3cadec9fe153558391f30ac2641a534ad7fb8a9d255c8f57f0e8a04a'
EGO=np.array([5.224,2.05,1.8])
ARM=1.458
WB=2.8
def h(b):return hashlib.sha256(b).hexdigest()
def obj_hash(x):return h(json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':')).encode())
def read(p):return json.loads(Path(p).read_bytes())
def write(p,data):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    buf=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
    if p.exists():
        if p.read_bytes()!=buf: raise ValueError(f'Immutable result exists: {p}')
        return
    tmp=p.with_suffix('.new');tmp.write_bytes(buf);tmp.replace(p)
def wrap(a):return (a+np.pi)%(2*np.pi)-np.pi
def unit(yaw):return np.stack([np.cos(yaw),np.sin(yaw)],axis=-1)
def rot(a):
    c,s=math.cos(a),math.sin(a)
    return np.array([[c,-s],[s,c]])
def sat(A,B):
    def gap(a,b):
        delta=a[...,:2]-b[...,:2]
        forward=unit(a[...,2]); lateral=np.stack((-forward[...,1],forward[...,0]),-1)
        c,s=np.moveaxis(np.abs(unit(b[...,2]-a[...,2])),-1,0)
        return np.maximum(abs(np.sum(delta*forward,axis=-1))-.5*(a[...,3]+c*b[...,3]+s*b[...,4]),
                          abs(np.sum(delta*lateral,axis=-1))-.5*(a[...,4]+s*b[...,3]+c*b[...,4]))
    return np.maximum(gap(A,B),gap(B,A))
def contacts(before,after,dims):
    """Check common roster with adaptive subdivision. Report only actual intersections."""
    hits=[];near=[]
    for a in ('ego','a17','a3'):
        for b in after:
            if b==a or (b in ('ego','a17','a3') and b<a):continue
            if math.dist(after[a][:2],after[b][:2])>max(16.,sum(dims[b][:2])+6.):continue
            q=np.array([after[a]+list(dims[a][:2]),after[b]+list(dims[b][:2])])
            if before and b in before and a in before:
                start=np.array([before[a]+list(dims[a][:2]),before[b]+list(dims[b][:2])])
                d=q-start;d[:,2]=wrap(d[:,2])
                dist=np.linalg.norm(d[0,:2]-d[1,:2])+np.sum(abs(d[:,2])*np.linalg.norm(q[:,3:],axis=1)/2)
                if sat(*q)>dist:continue
                for n in (20,200,2000):
                    values=start+np.linspace(0,1,n+1)[:,None,None]*d
                    gaps=sat(values[:,0],values[:,1])
                    idx=np.flatnonzero(gaps<=0)
                    if len(idx):
                        hits.append([a,b,float(idx[0]/n)]);break
                    if np.min(gaps)>dist/(2*n):break
                else:near.append([a,b])
            elif sat(*q)<=0:hits.append([a,b,1.])
    if near:raise ValueError(('unresolved interval',near))
    return sorted(hits,key=lambda x:x[-1])

class Scene:
    def __init__(self):
        path=JOB/'hugsim_alignment_20261206/data/physics/map_tracks.json.gz'
        if not path.exists():path=JOB/'hugsim_alignment_20261206/restore_assets/data/physics/map_tracks.json.gz'
        registry=JOB/'scene065_edit_20261213/candidates.json'
        if not registry.exists():registry=registry.parent/'metric/candidates.json'
        names=read(registry)['aliases']
        assert names['a17']=='YvA59bBZRRmPjWGrqz0zGg' and names['a3']=='FDoqPvKui7wiOzIdTqqYiw'
        rev={tid:name for name,tid in names.items()}
        buf=path.read_bytes(); assert h(buf)==TRACK
        data=json.loads(gzip.decompress(buf)); fs=data['frames']
        self.t=(np.array([f['timestamp_us'] for f in fs])-fs[0]['timestamp_us'])*1e-6
        self.poses=np.array([f['ego'] for f in fs])
        self.poses[:,:3,3]+=np.array([f['map_offset'] for f in fs])
        self.log=[];self.dims=[]
        for i,fr in enumerate(fs):
            T=self.poses[i]
            ego=T@np.array([ARM,0,.9,1])
            row={'ego':[ego[0],ego[1],math.atan2(T[1,0],T[0,0])]};dim={'ego':EGO.tolist()}
            for box in fr['boxes']:
                if box['type']==3:continue
                x,y,_=np.array(box['xyz'])+fr['map_offset']
                a=rev.get(box['track_id'],'track_'+str(box['track_index']))
                row[a]=[x,y,box['yaw']];dim[a]=box['dimensions']
            self.log.append(row);self.dims.append(dim)
        self.offset=self.log[160]['ego'][2]
        self.right=np.array([math.sin(self.offset),-math.cos(self.offset)])
        u=np.clip((self.t-self.t[10])/(self.t[45]-self.t[10]),0,1)
        self.cut=np.array([r['a17'] for r in self.log])
        self.cut[:,:2]-=3.18*(u**3*(10+u*(-15+6*u)))[:,None]*self.right
        vel=np.gradient(self.cut[:,:2],self.t,axis=0)
        self.cut[11:45,2]=np.arctan2(vel[11:45,1],vel[11:45,0])
        self.lanes={}
        for feature in data['features']:
            k=feature['id']
            if k in ('182','186','46'):
                p=feature.get('lane',feature.get('road_line'))['polyline']
                self.lanes[k]=np.array([[v['x'],v['y']] for v in p])
        assert len(self.log)==199 and all('a17' in r and 'a3' in r for r in self.log)
    def lane(self,pose,key='182'):
        points=self.lanes[key]; yaw=self.offset
        S=points@unit(yaw);D=points@self.right
        return float(pose[:2]@self.right-np.interp(pose[:2]@unit(yaw),S,D))
    def rear(self,i,pose):
        ref=self.log[i]['ego']
        T=self.poses[i].copy();R=rot(pose[2]-ref[2])
        T[:2,3]=pose[:2]+R@(T[:2,3]-ref[:2])
        T[:2,:3]=R@T[:2,:3]
        assert np.linalg.norm((T@[ARM,0,.9,1])[:2]-pose[:2])<1e-6
        return T
    def motion(self,i):
        j=max(i,1)
        speed=np.linalg.norm(self.poses[j,:2,3]-self.poses[j-1,:2,3])/(self.t[j]-self.t[j-1])
        yaw_rate=wrap(self.log[j]['ego'][2]-self.log[j-1]['ego'][2])/(self.t[j]-self.t[j-1])
        return float(speed),float(yaw_rate)
    def preset(self,i,mode='brake'):
        a={k:self.log[i][k] for k in ('ego','a3','a17')}
        a['a17']=self.cut[i].tolist()
        if i>=30 and mode!='log':
            dec=3 if mode=='brake' else 0
            t=min(self.t[i]-self.t[30],8.64/max(1e-8,dec))
            x,y,yaw=self.log[30]['ego']
            a['ego']=[*(np.array([x,y])+t*(8.64-.5*dec*t)*unit(yaw)),yaw]
        return a
    def metrics(self,i,actors):
        e=np.array(actors['ego']); dim=self.dims[i]
        a=np.array(actors['a17']); delta=a[:2]-e[:2]
        c,s=abs(unit(e[2]-a[2]))
        along=float(delta@unit(e[2]))-.5*(EGO[0]+dim['a17'][0]*c+dim['a17'][1]*s)
        return dict(gap_m=along,lateral_m=float(delta@unit(e[2]+np.pi/2)),
            a17_to_lane_m=self.lane(a),a17_to_line_m=self.lane(a,'46'),ego_to_lane_m=self.lane(e),
            a3_to_lane_m=self.lane(np.asarray(actors['a3']),'186'))
def advance(pose,speed,accel,steer,dt):
    yaw=pose[2];p=np.asarray(pose[:2])-ARM*unit(yaw)
    v=max(0.,speed+dt*accel); dur=min(dt,speed/(-accel)) if accel<0 else dt
    dist=.5*(v+speed)*dur
    dyaw=math.tan(steer)/WB*dist
    pos=p+dist*np.sinc(dyaw/(2*np.pi))*unit(yaw+dyaw/2)+ARM*unit(yaw+dyaw)
    return [*pos,yaw+dyaw],v,dyaw/dt

if __name__=='__main__':
    s=Scene()
    for c in ('coast','brake','log'):
        prev=None;hit=None
        for i in range(81):
            world=dict(s.log[i],**s.preset(i,c))
            hits=contacts(prev,world,s.dims[i]);prev=world
            if hits:
                hit=(i,hits);break
        print(c,hit)
    print('cross',next(i for i in range(81) if s.lane(s.cut[i],'46')<=0))
    for r in read(ROOT/'frames.json'):
        for k,x in s.preset(r['raw']).items(): assert np.max(np.abs(np.array(x)-r['actors'][k]))<1e-8
