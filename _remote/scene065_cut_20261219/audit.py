"""Audit the simulator, model inputs, and controlled differences, then export small receipts."""
from run import *
from PIL import Image
import itertools

def first(rows,test):
    return next((i for i,x in enumerate(rows) if test(*x)),None)
def xy(a,b,k):
    return math.dist(a['actors'][k][:2],b['actors'][k][:2])
def decision(x,k='a3'):
    return x.get('smart',{}).get('decisions',{}).get(k,{})
def compare(left,right):
    pairs=list(zip(left,right))
    def peak(k):
        return max(xy(a,b,k) for a,b in pairs)
    def acc(x):
        return x.get('applied',{}).get('accel',0)
    def dist(a,b):
        if 'plan' not in a or 'plan' not in b:return 0.
        return float(np.linalg.norm(np.array(a['plan'])-b['plan'],axis=1).max())
    va=[b['speed']-a['speed'] for a,b in pairs]
    da=[acc(b)-acc(a) if 'applied' in a and 'applied' in b else 0. for a,b in pairs]
    return dict(n=len(pairs),first_rgb=first(pairs,lambda a,b:'sensor' in a and 'sensor' in b and a['sensor']['rgb']!=b['sensor']['rgb']),
        first_plan_1mm=first(pairs,lambda a,b:dist(a,b)>.001),max_plan_m=max(dist(a,b) for a,b in pairs),
        first_control=first(pairs,lambda a,b:'applied' in a and 'applied' in b and max(abs(a['applied'][k]-b['applied'][k]) for k in ('accel','steer'))>1.e-5),
        first_ego_1mm=first(pairs,lambda a,b:xy(a,b,'ego')>.001),peak_ego_m=peak('ego'),
        min_dv_mps=min(va),max_dv_mps=max(va),min_da_mps2=min(da),max_da_mps2=max(da),
        first_extra_brake_05=next((i for i in range(10,len(da)-2) if max(da[i:i+3])<-.5 and max(acc(b) for a,b in pairs[i:i+3])<-.5),None),
        first_logits=first(pairs,lambda a,b:decision(a) and decision(b) and decision(a)['logits_sha256']!=decision(b)['logits_sha256']),
        first_token=first(pairs,lambda a,b:decision(a) and decision(b) and decision(a)['token']!=decision(b)['token']),
        first_a3_1mm=first(pairs,lambda a,b:xy(a,b,'a3')>.001),peak_a3_m=peak('a3'),peak_a17_m=peak('a17'))
def audit(folder,lbl,s):
    d=folder/lbl; roll=read(d/'rollout.json');rows=roll['states'];prev=None
    nimg=protected=changed=0;camera=0.;evidence=[];px=[]
    for i,r in enumerate(rows):
        assert r==read(d/'states'/('%03d.json'%i)) and r['raw']==i
        full=dict(s.log[i],**r['actors'])
        assert r['state']==obj_hash(full) and contacts(prev,full,s.dims[i])==r['hits']
        assert not r['hits'] or i==len(rows)-1
        if i>10:
            p=rows[i-1];a=p['applied']
            expected,v,yr=advance(p['actors']['ego'],p['speed'],a['accel'],a['steer'],s.t[i]-s.t[i-1])
            assert r['actors']['ego']==expected and v==r['speed'] and yr==r['rate']
        prev=full
        if roll['controllers']['a17']=='fixed': assert np.allclose(full['a17'],s.cut[i],rtol=0,atol=1e-10)
        for name in ('a17','a3'):
            if roll['controllers'][name]=='log':assert full[name]==s.log[i][name]
        if 'smart' in r: assert r['smart']['history_range']==[i-10,i] and i%5==0
        if 'sensor' in r:
            path=d/('raw%03d'%i)
            proof=read(path/'sensor.json')
            assert h((path/'sensor.json').read_bytes())==r['sensor']['receipt']
            assert proof['raw']==i and proof['actors']==r['actors'] and proof['checkpoint']==MODEL
            assert not proof['diffusion'] and proof['rig_error']<1e-8 and proof['camera_error']<3e-5
            camera=max(camera,proof['camera_error'])
            if proof.get('road_atlas'):assert proof['road_atlas']['history'][1]<i
            for j,c in enumerate(CAMS):
                m=proof['views'][c]
                img=path/(c+'.png')
                assert m['sha256']==h(img.read_bytes()) and m['rgb_sha256']==r['sensor']['rgb'][j]
                with Image.open(img) as im:assert im.size==(480,320) and im.mode=='RGB'
                repair=m.get('repair',{})
                protected+=repair.get('changed_protected_px',0);changed+=repair.get('changed_px',0)
                nimg+=1
            px.append(r['sensor']['px']['a17'][1])
        if 'plan' in r:
            assert 'sensor' in r and np.asarray(r['plan']).shape==(6,2)
            assert i%5==0 and not r['hits'] and r['uniad']['ok']
        evidence.append([i,r['state'],r.get('sensor',{}).get('receipt'),obj_hash(r.get('uniad')),obj_hash(r.get('plan')),obj_hash(r.get('smart'))])
    assert protected==0
    cross=next((r['raw'] for r in rows if r['a17_to_line_m']<=0),None)
    cond=[r['gap_m'] for r in rows if r['a17_to_line_m']<=0]
    steps=[r for r in rows if 'applied' in r]
    brakes=[r['raw'] for r in steps if r['applied']['accel']<-.5]
    result=dict(states=len(rows),controllers=roll['controllers'],hit=roll['collision'],end_speed=rows[-1]['speed'],
      min_speed=min(r['speed'] for r in rows),first_brake=brakes[0] if brakes else None,cross=cross,
      min_gap_after_cross=min(cond) if cond else None,max_ego_lane_m=max(abs(r['ego_to_lane_m']) for r in rows),
      frames_per_view=nimg//3,camera_err=camera,changed_px=changed,changed_protected_px=protected,
      min_a17_px=min(px) if px else None,smart=sum('smart' in r for r in rows),uniad=sum('plan' in r for r in rows),
      rollout_sha=h((d/'rollout.json').read_bytes()),audit_sha=obj_hash(evidence))
    return rows,result,evidence

def export(name):
    folder=ROOT/'work'/name; s=Scene()
    settings=read(folder/'settings.json');src={};summary={};records={}
    for f in sorted(folder.glob('*/rollout.json')):
        k=f.parent.name
        src[k],summary[k],records[k]=audit(folder,k,s)
    assert src
    comp={}
    for l,r in [('base','L1'),('base','L1_replay'),('L1_replay','L1'),('L1','L2'),('L2_blind','L2'),('L2_log','L2'),('L2','L3'),('L3','L3_late')]:
        if l not in src or r not in src:continue
        result=compare(src[l],src[r]);comp[l+'__'+r]=result
        assert all(a['state']==b['state'] for a,b in zip(src[l][:11],src[r][:11]))
        if 'sensor' in src[l][0]:
            for i in (0,5,10):
                a,b=src[l][i],src[r][i]
                assert a['sensor']['rgb']==b['sensor']['rgb']
                if 'plan' in a and 'plan' in b:assert np.max(np.abs(np.array(a['plan'])-b['plan']))<.001
        if l=='base' and r=='L1_replay':assert result['peak_ego_m']==0
        if r=='L2' and l.startswith('L'):assert result['peak_a17_m']==0
    out=folder/'export';out.mkdir(exist_ok=True)
    data=dict(run=name,settings=settings,elapsed_s=read(folder/'success.json')['seconds'],cases=summary,contrast=comp,
        track=TRACK,checkpoint=MODEL,audit_script=h(Path(__file__).read_bytes()),model_info={})
    for k,rows in src.items():
        for r in rows:
            if 'uniad' in r and 'uniad' not in data['model_info']:data['model_info']['uniad']=r['uniad']
            if 'smart' in r:data['model_info']['smart']=r['smart']['model_sha256']
    write(out/'checks.json',data)
    write(out/'hashes.json',records)
    print(json.dumps(summary,indent=1),flush=True)
    return src
if __name__=='__main__':export(sys.argv[1])
