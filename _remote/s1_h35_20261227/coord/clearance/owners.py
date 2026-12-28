"""Assign protected returns to original Waymo training tracks after the frozen Z05 audit.
Run after support.py using the same CPU environment as audit.py.
"""
from audit import *
import support,inspect
def scan_owners():
    aliases=Q/'scene065_edit_20261213/candidates.json'
    names={v:k for k,v in read(aliases)['aliases'].items()}
    identity=lambda x:names.get(x,'other_'+hashlib.sha256(x.encode()).hexdigest()[:8])
    tracks={}
    owners={'all':{},'focus':{},'direct':{}}
    def audit(raw,frame,hits,mask,selected,veh,boxes,near,sids):
        labels=[v for v in frame.laser_labels if v.type in (1,2,4)]
        assert len(boxes)==len(labels)
        best=np.full(len(veh),np.inf)
        tags=np.full(len(veh),'',dtype='U32')
        pose=np.asarray(frame.pose.transform).reshape(4,4)
        for (x,y,z,yaw,l,w,h,speed),label in zip(boxes,labels):
            name=identity(label.id)
            assert np.allclose([x,y,z],[label.box.center_x,label.box.center_y,label.box.center_z])
            co=np.cos(yaw);si=np.sin(yaw)
            loc=(veh-[x,y,z])@np.array([[co,-si,0],[si,co,0],[0,0,1.]])
            dist=abs(loc)-np.array([l,w,h])*.5
            valid=(dist<=[.35+.1*speed,.35+.1*speed,.25]).all(1)
            score=dist.max(1)
            tags[valid&(score<best)]=name
            best[valid]=np.minimum(score[valid],best[valid])
            tracks.setdefault(name,[]).append((raw,*(pose[:3,:3]@[x,y,z]+pose[:3,3]),speed,int(label.type)))
        def add(sub,key):
            name,count=np.unique(tags[key],return_counts=True)
            assert '' not in name
            for t,n in zip(name,count):
                row=owners[sub].setdefault(str(t),dict(n=0,frames=[]))
                row['n']+=int(n)
                if raw not in row['frames']:row['frames'].append(raw)
        for j,ix in enumerate(hits):
            if len(ix):
                key=np.searchsorted(selected,ix)
                add('all',key)
                if mask[j]:add('focus',key)
        add('direct',np.searchsorted(selected,sids[near<=.15]))
    assert sha(HOME/'support.py')==read(HOME/'support.json')['source']
    fn=inspect.getsource(support.probe)
    assert fn.count('        facts=')==1
    fn=fn.replace('        facts=','        associate(i,frame,hits,target,selected,veh,boxes,nearest,j)\n        facts=')
    fn=fn[:fn.index("    p=HOME/'support.json'")]
    ns=dict(vars(support),associate=audit)
    exec(fn,ns)
    ns['probe']()
    base=read(HOME/'support.json')
    for k,s in (('focus','focus'),('all','all_z05')):
        assert sum(v['n'] for v in owners[k].values())==base[s]['returns']['column']
    active={t for sub in owners.values() for t in sub}
    motion={}
    for name in sorted(active):
        a=np.array(tracks[name])
        motion[name]=dict(samples=len(a),max_xy_span_m=float(pdist(a[:,1:3]).max()),speed_mps_q=pct(a[:,4]),type=int(a[0,5]))
    record=dict(source=sha(__file__),prior=sha(HOME/'support.json'),aliases=sha(aliases),returns=owners,motion=motion,
      protocol='Re-run the frozen Z05 all-centres scan. Assign each return inside an expanded label to its most interior matching raw-time annotation. Counts are centre-return pairs. Track spans use only training times with column or direct evidence in the scene.')
    p=HOME/'owners.json';text=json.dumps(record,indent=1,allow_nan=False)+'\n'
    if p.exists():assert p.read_text()==text
    else:p.write_text(text)
    print('PASS',{k:{n:t['n'] for n,t in group.items()} for k,group in owners.items()},motion,flush=True)
if __name__=='__main__':scan_owners()
