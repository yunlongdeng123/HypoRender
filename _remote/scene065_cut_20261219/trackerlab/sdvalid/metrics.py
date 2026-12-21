"""Paired, frozen-history SparseDrive experiments. All oracle replacements are offline."""
import sys,json,hashlib,math
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
B=D.parent/'bev065'
J=D.parents[1]
sys.path[:0]=[str(B),str(J)]
import world as w, physics as ph, plan_controller as pc, verify_geom as vg
from run import Tracker

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def compact(v):
    if isinstance(v,dict):return {k:compact(x) for k,x in v.items()}
    if isinstance(v,(np.ndarray,list,tuple)):return [compact(x) for x in v]
    if isinstance(v,(np.floating,float)):return round(float(v),6)
    if isinstance(v,np.integer):return int(v)
    return v
def payload(v):return json.dumps(compact(v),allow_nan=False,separators=(',',':'))
def rf(ego,points):
    xy=(np.asarray(points)[:,:2]-np.asarray(ego[:2]))@w.rot(ego[2])
    return np.c_[-xy[:,1],xy[:,0]]
def gt(sc,i):
    return rf([*sc.poses[i,:2,3],sc.log[i]['ego'][2]],sc.poses[i+5:i+31:5,:2,3])
def load(n):
    folder=D/f'gpu0{n}'
    exp='ref' if n==1 else 'plain'
    def alias(k):return k.replace('_'+exp,'')
    files={alias(p.parent.name):p for p in folder.glob('*/complete.json')}
    scores={alias(p.stem):p for p in (folder/'scores').glob('*.json')}
    assert len(files)==14 and len(scores)==6
    sets={k:read(p) for k,p in files.items()}
    post={k:read(p) for k,p in scores.items()}
    for k,p in post.items():
        assert p['complete_sha']==sha(files[k]) and p['exact_replay'] and p['script']==sha(D/'oracle.py')
        for r,z in zip(p['rows'],sets[k]['steps']):
            assert r['raw']==z['raw'] and r['native']==z['mode']
            assert np.max(abs(np.asarray(r['candidates_rf'][r['native']])-z['plan']))<.00001
    assert all(x['device']=='cuda' and x['code'][str((D/'collect.py').relative_to(J))]==sha(D/'collect.py') for x in sets.values())
    return {k:v['steps'] for k,v in sets.items()}, {k:v['rows'] for k,v in post.items()}, dict(
        sha={str(p.relative_to(D)):sha(p) for p in [*files.values(),*scores.values()]},
        weight=sets['base0']['weight'],peak_mib=max(x['peak_vram'] for x in sets.values())/2**20,
        arch_delta={k:v['archived_max_abs_diff_m'] for k,v in post.items() if k in ('base0','L10')},
        calls=sum(1+sum(name in r for name in ('swap','zero_status','prevspeed','repeat')) for v in sets.values() for r in v['steps']),
        decisions=sum(len(v['rows']) for v in post.values()))
def audit_inputs(data,archive):
    counts=dict(repeated=0,archived=0,paired=0,swapped=0,speed=0)
    for k,rows in data.items():
        for j,r in enumerate(rows):
            i=r['raw']
            assert i==5*j+int(k.split('_')[0][-1])
            x=DATA[0][k][j]
            assert (r['image'],r['meta'],r['bgr'])==(x['image'],x['meta'],x['bgr'])
            counts['repeated']+=1
            if k in archive:
                a=archive[k][i]['sparsedrive']
                assert a['image_tensor_sha256']==r['image'] and a['bgr_sha256']==r['bgr']
                counts['archived']+=1
            if k.startswith('real'):
                y=data[k.replace('real','native')][j]
                assert y['meta']==r['meta'] and r['image']!=y['image']
                counts['paired']+=1
                if 'swap' in r:
                    assert r['swap']['image']==y['image'] and y['swap']['image']==r['image']
                    counts['swapped']+=2
            if k.endswith('_speed'):
                y=data[k.split('_')[0]][j]
                assert y['image']==r['image'] and y['meta']==r['meta']
                counts['speed']+=1
    return counts
def log_metrics(sc,data,phase,suffix):
    start=phase+10
    items={}
    plans=[]
    for arm in ('real','native'):
        key=arm+str(phase)+suffix
        rows=data[key][2:11]
        truth=np.asarray([gt(sc,r['raw']) for r in rows])
        p=np.asarray([r['plan'] for r in rows])
        plans.append(p)
        err=np.linalg.norm(p-truth,axis=2)
        bias=np.asarray([r['v_pred']-r['speed'] for r in rows])
        items[arm]=dict(takeover=p[0,0,1],v_bias=bias.mean(),v_abs=abs(bias).mean(),
            ade=err.mean(),fde=err[:,-1].mean(),fwd_bias=(p[:,0,1]-truth[:,0,1]).mean(),
            first_abs=abs(p[:,0,1]-truth[:,0,1]).mean(),right_bias=(p[:,1,0]-truth[:,1,0]).mean())
    diff=np.linalg.norm(plans[0]-plans[1],axis=2)
    return dict(raw=[start,start+40],**items,paired_ade=diff.mean(),paired_half=diff[:,0].mean(),paired_3s=diff[:,-1].mean())
def detail(sc,data,key):
    ans=[]
    for j,r in enumerate(data[key][2:11],2):
        i=r['raw']
        v=dict(raw=i,speed=r['speed'],estimate=r['v_pred'],first=r['plan'][0][1],right=r['plan'][1][0],mode=r['mode'])
        if key.startswith(('real','native')):v['logged']=gt(sc,i)[0,1]
        for name in ('speed','iso'):
            if key+'_'+name in data:v[name+'_first']=data[key+'_'+name][j]['plan'][0][1]
        for name in ('repeat','swap','prevspeed','zero_status'):
            if name in r:
                p=np.array(r[name]['plan'])
                v[name]=p[0,1]
                v[name+'_delta']=np.linalg.norm(p-r['plan'],axis=1).mean()
        ans.append(v)
    return ans

def replay(sc,archive,arm,rows,scored,option,fixed,verify=False):
    # No re-render. Either re-attach all goals at each rear axle or preserve world targets.
    t=Tracker()
    if option=='handoff':t.acc,t.steer=initial(sc)
    record=[]
    for i in range(56):
        if i<=10:ego=sc.log[i]['ego'];speed=sc.motion(i)[0]
        cmd=None
        if 10<=i<55:
            dt=sc.t[i+1]-sc.t[i]
            if i%5==0:
                j=i//5
                z=rows[j];assert z['raw']==i
                points=z['plan']
                if option=='joint' or (option=='only25' and i==25):
                    r=scored[j]
                    mode=r['arms']['joint']['mode']
                    if mode!=r['native']:points=r['candidates_rf'][mode]
                if fixed:
                    src=archive[arm][i]['actors'] if arm in archive else sc.log[i]
                    xy=pc._target(dict(plan=points,actors=src),pc._rear(ego),'world')
                    points=np.c_[-xy[:,1],xy[:,0]]
                t.set_plan(points,ego,speed)
            cmd=t.command(ego,speed,sc.t[i]-sc.t[i-i%5],dt)
        record.append(dict(ego=ego,speed=speed,applied=cmd))
        if cmd:ego,speed,_=w.advance(ego,speed,cmd['accel'],cmd['steer'],dt)
    worlds,states,hit,_=ph.execute(sc,arm=='L10',record)
    if verify:
        check=vg.audit(sc,worlds,ph.FOCUS)
        other=check['first']
        if hit:
            assert hit['raw']==other['raw'] and hit['pair']==other['pair'] and abs(hit['fraction']-other['fraction'])<2e-6
        else:assert other is None
    return dict(half=np.linalg.norm(pc._rear(states[15]['ego'])[:2,3]-pc._rear(states[10]['ego'])[:2,3]),hit=hit,stop=len(states)-1,right=sc.lane(states[-1]['ego']),speed=states[-1]['speed'],
        first_accel=states[10]['applied']['accel'],accel25=states[25]['applied']['accel'],
        right50=sc.lane(states[50]['ego']) if len(states)>50 else None)
def sample_geometry(sc,ego,i,cut,row):
    targets=[(sc.cut[k] if cut else sc.log[k]['a17']) for k in range(i,i+31,5)]
    p=rf(ego,targets)
    yaw=[ego[2]-x[2] for x in targets]
    dims=[sc.dims[k]['a17'][:2] for k in range(i,i+31,5)]
    return dict(a17=p,yaw=yaw,dims=dims,ego=w.EGO[:2],arm=w.ARM)
def check_path(sc,ego,i,cut,r):
    # Independent polygon check of the six swept paths, with points rounded to 10 micrometres.
    times=[];mins=[]
    for path in r['candidates_rf']:
        pts=np.vstack([[0.,0.],path])
        R=w.rot(ego[2])
        grads=np.gradient(pts,axis=0)
        yaw=ego[2]-np.arctan2(grads[:,0],grads[:,1]);yaw[0]=ego[2]
        xy=np.asarray(ego[:2])+np.c_[pts[:,1],-pts[:,0]]@R.T+w.ARM*(w.unit(yaw)-w.unit(ego[2]))
        poses=np.stack([np.interp(np.arange(31),np.arange(0,31,5),col) for col in np.c_[xy,yaw].T],axis=1)
        best=float('inf');hit=None
        for j in range(1,31):
            a=vg._motion(poses[j-1],poses[j],w.EGO)
            z=lambda t:sc.cut[t] if cut else sc.log[t]['a17']
            b=vg._motion(z(i+j-1),z(i+j),sc.dims[i+j]['a17'])
            u,best,_,_=vg._interval(a,b,False,True,best)
            if u is not None:
                hit=(j-1+u)*.1
                break
        times.append(hit);mins.append(best if hit is None else 0.)
    for a,b in zip(r['physical_s'],times):
        assert (a is None)==(b is None) and (a is None or abs(a-b)<.001),(i,a,b)
    return mins

def initial(sc):
    # Speed readings are averages over adjacent intervals. Estimate acceleration at the midpoint.
    v,rate=sc.motion(10)
    acc=2*(v-sc.motion(9)[0])/(sc.t[10]-sc.t[8])
    ang=math.atan(w.WB*rate/v)
    assert -6<=acc<=2.5 and abs(ang)<=.4
    return float(acc),ang

def braking(sc,a):
    v=sc.motion(10)[0]
    s=0.
    for j in range(10,15):
        dt=sc.t[j+1]-sc.t[j]
        a=max(-6.,a-6.*dt)
        s+=dt*(v+.5*a*dt)
        v+=a*dt
    return s

def transplant(sc,archive,post):
    # Re-attach identical relative knots to one edited component of the start pose.
    # Hold traffic, actor trajectory, plan coordinates and all future times fixed.
    # This is a geometric sensitivity test only; it does not predict a new policy output.
    from oracle import physical
    result=[]
    for j in range(2,11):
        i=j*5
        log=np.asarray(sc.log[i]['ego'])
        actual=np.asarray(archive['base0'][i]['actors']['ego'])
        lat,along=rf(log,[actual])[0]
        def mix(side,fwd,heading):
            return [*(log[:2]+w.rot(log[2])@np.array([fwd,-side])),heading]
        states=dict(log=log,right=mix(lat,0,log[2]),along=mix(0,along,log[2]),
                    heading=mix(0,0,actual[2]),xy=mix(lat,along,log[2]),actual=actual)
        cases={};viz={}
        for k in ('real0','native0','base0'):
            r=post[k][j]
            values={};hot={}
            for name,ego in states.items():
                times=physical(sc,i,ego,False,np.asarray(r['candidates_rf']))
                values[name]=[z for z,t in enumerate(times) if t is None]
                if name in ('log','heading'):hot[name]=times
                if name==('actual' if k=='base0' else 'log'):assert values[name]==r['physical_clear']
            cases[k]=values
            viz[k]=dict(times=hot,paths=r['candidates_rf'],selected=r['native'])
        if post is POST[0]:
            geom=sample_geometry(sc,log,i,False,None)
            allposes=[sc.log[t]['a17'] for t in range(i,i+31)]
            geom.update(a17=rf(log,allposes),yaw=[log[2]-x[2] for x in allposes],
                        dims=[sc.dims[t]['a17'][:2] for t in range(i,i+31)])
            VIZ.append(dict(key=viz,**geom))
        result.append(dict(raw=i,right=lat,forward=along,yaw_deg=math.degrees(log[2]-actual[2]),cases=cases))
    return result

def main():
    sc=w.Scene()
    archive={k:read(J/'work/sd_live_native'/k[:-1]/'rollout.json')['states'] for k in ('base0','L10')}
    global DATA,VIZ,POST
    VIZ=[]
    DATA,POST,META=map(list,zip(*(load(m) for m in (1,2,3))))
    assert len({m['weight'] for m in META})==1
    results=[];examples={};xy={}
    for n,(data,post,meta) in enumerate(zip(DATA,POST,META)):
        inputs=audit_inputs(data,archive)
        log={str(p)+s:log_metrics(sc,data,p,s) for p in [0,4] for s in (['','_iso','_speed'] if not p else ['','_iso'])}
        cases={};modes={}
        for key in ('base0','L10','real0','native0'):
            live=key in archive
            roster=['baseline','speed','handoff']+(['only25','joint'] if live else ['iso'])
            for option in roster:
                for fixed in (False,True):
                    name=key+'_'+option+('_map' if fixed else '_local')
                    rows=data[key+'_'+option] if option in ('speed','iso') else data[key]
                    cases[name]=replay(sc,archive,key,rows,post[key],option,fixed,n==0 and not fixed)
            if not live:continue
            short=[]
            for r in post[key][2:]:
                i=r['raw']
                ego=archive[key][i]['actors']['ego']
                mins=check_path(sc,ego,i,key=='L10',r)
                v=dict(raw=i,clear=r['physical_clear'],selected={k:a['mode'] for k,a in r['arms'].items()},
                    fallback=[k for k,a in r['arms'].items() if a['all_collision_fallback']],
                    score=r['association'].get('score'),fde=r['association'].get('motion_fde_m'),
                    position=r['association'].get('position_m'),gap=mins)
                short.append(v)
                if n==0:
                    examples.setdefault(key,[]).append(dict(**sample_geometry(sc,ego,i,key=='L10',r),
                        **{k:r[k] for k in ('raw','association','physical_s','arms','candidates_rf','logits')},gap=mins))
            modes[key]=short
        for k in ('real0','native0','real4','native4'):
            modes[k]=dict(ticks=len(post[k]),clear=sum(len(r['physical_clear']) for r in post[k]),total=6*len(post[k]))
        results.append(dict(transplant=transplant(sc,archive,post),inputs=inputs,meta=meta,log=log,replay=cases,modes=modes,
                        detail={k:detail(sc,data,k) for k in post}))
        print(n+1,meta['calls'],meta['decisions'],inputs,flush=True)
    for key in POST[0]:
        raw=np.asarray([[r['plan'] for r in d[key][:11]] for d in DATA])
        delta=np.linalg.norm(raw[1:]-raw[:1],axis=-1)
        xy[key]=dict(median=np.median(delta),max=delta.max(),first_max=delta[:,:,0].max())
    sources=[*sorted(D.glob('*.py')),B/'physics.py',B/'plan_controller.py',B/'verify_geom.py',J/'world.py',J/'run.py',D/'coordinates.json']
    acc,angle=initial(sc)
    handoff=dict(acc=acc,angle=angle,reset_min=braking(sc,0),warm_min=braking(sc,acc),logged=gt(sc,10)[0,1])
    full=dict(schema=1,handoff=handoff,sources={str(p.relative_to(J)):sha(p) for p in sources},paired=results,repeat_delta=xy)
    (D/'analysis.json').write_text(payload(full)+'\n')
    data=dict(viz=VIZ,handoff=handoff,transplant=results[0]["transplant"],samples=examples,detail=results[0]['detail'],logs=[r['log'] for r in results],cases=[r['replay'] for r in results])
    (D/'sdvalid_data.js').write_text('const SD='+payload(data)+';\n')
if __name__=='__main__':main()
