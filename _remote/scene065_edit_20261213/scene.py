"""World inputs are metric map poses at box centres. Column transforms, z up."""
import hashlib, json, math, os
from pathlib import Path
import numpy as np

J = Path(os.environ.get('SCENE065_JOBS', '/root/autodl-tmp/_wsjob'))
A = J/'streetworld_iteration_20261212'
R = J/'S1_front3_recam199_20261211'
S = J/'S1_front3_vehicle_box_only_20261210'
ROOT = Path(__file__).resolve().parent
SHA = '1430ef8bcf1d4791980d3bb15fb8a1225addb8e0a83f9dce46dfb36cecdebc33'
CAMS = ('front_left','front','front_right')
REGISTRY=json.loads((ROOT/'registry.json').read_bytes())
CATALOG=json.loads((ROOT/'candidates.json').read_bytes())
if CATALOG['sha256']!=REGISTRY['catalog_sha'] or set(CATALOG['aliases'])!=set(REGISTRY['aliases']):
    raise ValueError('candidate registry mismatch')
NAMES={a:r['tag'] for a,r in REGISTRY['aliases'].items() if r['renderable']}
TAGS={tag:REGISTRY['aliases'][a]['object_id'] for a,tag in NAMES.items()}
ALIAS=np.full(256,'',dtype='<U10')
ALIAS[0]='static'
for alias,tag in NAMES.items(): ALIAS[tag]=alias
P0 = ('a9','a20','a3')

def read(p):
    return json.loads(Path(p).read_bytes())

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''): h.update(block)
    return h.hexdigest()

def save(p,obj):
    p=Path(p)
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=1)+'\n',encoding='utf8')
    tmp.replace(p)

def pose(x,y,z,yaw):
    c,s=math.cos(yaw),math.sin(yaw)
    return np.array([[c,-s,0,x],[s,c,0,y],[0,0,1,z],[0,0,0,1]],float)

def rigid(m):
    m=np.asarray(m,dtype=float)
    if m.shape!=(4,4) or not np.isfinite(m).all() or not np.allclose(m[3],[0,0,0,1],rtol=0,atol=1e-9):
        raise ValueError('expected finite 4x4 homogeneous matrix')
    r=m[:3,:3]
    if np.linalg.det(r)<=0 or np.max(abs(r.T@r-np.eye(3)))>1e-5:
        raise ValueError('expected proper rotation')
    return m

def overlap(a,b):
    # Full oriented-box SAT, returns the smallest signed penetration on a separating axis.
    p,q=np.array(a['pose']),np.array(b['pose'])
    u,v=p[:3,:3],q[:3,:3]
    axes=np.vstack([u.T,v.T,np.cross(u.T[:,None],v.T).reshape(-1,3)])
    z=np.linalg.norm(axes,axis=1)
    axes=axes[z>1e-8]/z[z>1e-8,None]
    r=abs(axes@u)@np.array(a['dims'])/2+abs(axes@v)@np.array(b['dims'])/2
    return float(np.min(r-abs(axes@(p[:3,3]-q[:3,3]))))

def inputs():
    src=A/'wosac/inputs/local065.json'
    d=read(src)
    assert d['sdc']==0 and len(d['tracks'])==27
    tracks={r['id']:r for r in d['tracks']}
    roster={}
    for name,tag in dict(ego=0,**NAMES).items():
        idx=TAGS.get(tag,0)
        track=tracks[idx]
        roster[name]=dict(tag=tag,object_id=idx,pose=pose(*track['states'][-1][:4]).tolist(),dims=track['dims'])
    return dict(checkpoint=SHA,anchor_raw=70,units='map metres, box centres, z up',input_sha=sha(src),roster=roster)

class World:
    def __init__(self,src):
        if src['checkpoint']!=SHA or src['anchor_raw']!=70: raise ValueError('incorrect scene')
        self.base=src['roster']
        self.P={k:rigid(v['pose']) for k,v in self.base.items()}

    def compile(self,timestamp,ego_pose=None,actors=None,cameras=CAMS):
        """Sparse absolute overrides. Unspecified actors keep their raw070 poses."""
        if not math.isfinite(timestamp) or timestamp<0: raise ValueError('simulation time must be nonnegative')
        if not cameras or len(cameras)!=len(set(cameras)) or set(cameras)-set(CAMS): raise ValueError('camera selection')
        delta=np.eye(4)
        current={name:dict(item) for name,item in self.base.items()}
        if ego_pose is not None:
            current['ego']['pose']=rigid(ego_pose).tolist()
            if not np.array_equal(ego_pose,self.P['ego']):delta=rigid(ego_pose)@np.linalg.inv(self.P['ego'])
        motions,removed={},set()
        if actors is not None and not isinstance(actors,dict): raise ValueError('expected actor mapping')
        seen=set()
        for entry,change in (actors or {}).items():
            if not isinstance(entry,str):raise ValueError('expected a candidate alias')
            name=entry.lower()
            if name in seen:raise ValueError('duplicate candidate alias '+name)
            seen.add(name)
            if name in REGISTRY['aliases'] and name not in NAMES:
                raise ValueError('candidate has no independent raw070 visual asset: '+name)
            if name not in NAMES or not isinstance(change,dict) or set(change)-{'active','pose'}:
                raise ValueError('unknown actor or fields '+str(name))
            if type(change.get('active',True)) is not bool:raise ValueError('active must be boolean')
            tag=NAMES[name]
            if 'pose' in change: rigid(change['pose'])
            if not change.get('active',True):
                removed.add(tag)
                del current[name]
                continue
            mat=rigid(change.get('pose',self.P[name]))
            if not np.array_equal(mat,self.P[name]):
                motions[tag]=mat@np.linalg.inv(self.P[name])
                current[name]['pose']=mat.tolist()
        return dict(timestamp=float(timestamp),cameras=tuple(cameras),delta=delta,motions=motions,removed=removed,roster=current)

    def local(self,name,forward=0,left=0,yaw_deg=0):
        return (self.P[name]@pose(forward,left,0,math.radians(yaw_deg))).tolist()

def build(src):
    w=World(src)
    rows=[]
    def add(key,group,t=0.,ego=None,actors=None):
        request=dict(timestamp=t,ego_pose=ego,actors=actors or {})
        cur=w.compile(**request)['roster']
        pairs=[]
        for i,a in enumerate(cur):
            for b in list(cur)[:i]:
                if a not in P0 and b not in P0 and 'ego' not in (a,b):continue
                pen=overlap(cur[a],cur[b])
                if pen>0:pairs.append([a,b,pen])
        rows.append(dict(key=key,group=group,request=request,contacts=pairs,
                         gap_m=round(-overlap(cur['a9'],cur['a20']),5) if 'a9' in cur and 'a20' in cur else None))
    def changes(**spec):
        return {name:dict(active=False) if values is None else dict(pose=w.local(name,*values)) for name,values in spec.items()}
    add('base','base')
    for dist in (1,3,5):add('a9_'+str(dist),'E2',actors=changes(a9=(dist,)))
    add('both_5','E2',actors=changes(a9=(5,),a20=(5,)))
    add('delete_a9','E1',actors=changes(a9=None))
    add('delete_a3','E3',actors=changes(a3=None))
    for key,values in [('forward',(2,)),('lateral',(0,.8)),('yaw',(0,0,8)),('joint',(2,.8,8))]:
        add('a3_'+key,'A3',actors=changes(a3=values))
    add('ego_yaw','rig',ego=w.local('ego',0,0,4))
    add('ego_side','rig',ego=w.local('ego',0,.5))
    add('ego_a9','rig',ego=w.local('ego',1,0,2),actors=changes(a9=(1,)))
    add('a20_2','E4',actors=changes(a20=(2,)))
    path=A/'visual/extension/adapt'
    track=np.load(path/'trajectory.npy',allow_pickle=False)
    receipt=read(path/'result.json')['summary']
    assert track.shape==(121,27,4) and hashlib.sha256(track.tobytes()).hexdigest()==receipt['state_sha']
    assert not receipt['contacts']['new'] and not receipt['contacts']['ego']
    original=read(A/'wosac/inputs/local065.json')['tracks']
    assert np.array_equal(track[0],[r['states'][-1][:4] for r in original])
    slot={r['id']:j for j,r in enumerate(original)}
    for case in ['E4','E5']:
        for step in range(121):
            cmd={}
            for name,tag in NAMES.items():
                if case=='E4' and name not in ('a9','a20'):continue
                cmd[name]=dict(pose=pose(*track[step,slot[TAGS[tag]]]).tolist())
            ego=pose(*track[step,slot[0]]).tolist() if case=='E5' else None
            add(case+'_%03d'%step,case,step/10,ego,cmd)
    for r in rows:
        r['probe']=r['key'] in ('base','delete_a9','delete_a3','a9_1','a9_3','a9_5','both_5','ego_yaw','ego_side','ego_a9','a20_2') or r['group']=='A3' or (
            '_' in r['key'] and r['group'] in ('E4','E5') and r['key'].split('_')[1] in ('036','042','048','054','060','066','072','080'))
    assert len({r['key'] for r in rows})==len(rows)
    return dict(source=src,trajectory_sha=receipt['state_sha'],records=rows)

if __name__=='__main__':
    plan=build(inputs())
    save(ROOT/'inputs.json',plan['source'])
    save(ROOT/'plan.json',plan)
    print('queries',len(plan['records']),'probe',sum(r['probe'] for r in plan['records']))
    print('contacts',[(r['key'],r['contacts']) for r in plan['records'] if r['contacts']][:10])
    print('gap',[(r['key'],r['gap_m']) for r in plan['records'][:5]])
