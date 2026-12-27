"""Compare native physical depth on the exact D-15K held-out road returns.
Run 'depth_score.py check' once with the CPU environment before training.
Run 'depth_score.py score' after both 960 exports. No new visibility filtering.
"""
from pathlib import Path
from hashlib import sha256
import sys, json, os, io
import cv2
import numpy as np
cv2.setNumThreads(1)
A = Path(__file__).resolve().parent
W = Path('/root/autodl-tmp/_wsjob')
G = W/A.name
CACHE = G/'hires_map'
REC = A/'records'
H = W/'s1_a3_visibility_20261225'
PREF = A.parent/H.name/'records/pre.json'
VIEWS = W/'S1_full_scene_retrain_20261206/prepared/views.json'
D15 = W/'s1_d_scale_20261227/15k/audit'
PINS = {PREF:'052d6ae541c61c38be29280856ba7e92cdc73b3159a0144fcaf8dda340640bea',
        VIEWS:'193e3c0afe11e9d551db21a22bf2f7697a6fcb7dc96e2943cd0b534cae2a69f4'}
FOUR = (69,79,84,94)
LATE = (119,134,154,174,194)
CAM = {1:'CAM_FRONT',3:'CAM_FRONT_RIGHT'}
METHODS = ('D15','H15')
EXPECTED = {'front':1991,'right':4304,'late':12881}
LAYERS = {'static':('static_z','static_alpha'),'visible':('depth','alpha'),'delete':('delete_z','delete_alpha')}

def digest(p):
    return sha256(Path(p).read_bytes()).hexdigest()

def data(p):
    return json.loads(Path(p).read_bytes())

def write(p,d):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp = p.with_suffix('.part.'+str(os.getpid()))
    tmp.write_text(json.dumps(d,allow_nan=False,indent=1)+'\n')
    tmp.replace(p)

assert __debug__ and all(digest(p)==h for p,h in PINS.items())
PRE = data(PREF)
V = {(v['raw'],v['camera']):v for v in data(VIEWS)}
PAIRS = [(i,k) for i in FOUR+LATE for k in CAM if k==3 or i in FOUR]

def selected(i,k):
    key = f'{i:03}_{k}'
    file = H/'pre'/(key+'.npz')
    v = PRE['views'][key]
    assert v['held'] and i%5==4 and v['camera']==CAM[k] and v['raw']==i and v['k']==k
    assert v['sha']==digest(file) and v['timestamp_s']==V[i,CAM[k]]['timestamp_s']
    with np.load(file,allow_pickle=False) as p:
        rays = p['rays']
        x,y,z,owner,beam = rays.T
        x=x.astype(int)
        y=y.astype(int)
        use=(owner==0)&p['added'][y,x]
        assert p['safe'][y[use],x[use]].all() and (p['o'][y[use],x[use]]==4).all()
    assert len(set(beam[use]))==use.sum()
    return key,rays,use

def map_original():
    # pre.py replaces only the end of project(), before semantic filtering.
    # Re-run the identical path and independently reproject the static beams.
    sys.path.insert(0,str(A.parent/H.name))
    from pre import s,g
    for p,h in PRE['inputs'].items():
        if p.endswith('.py'):
            assert digest(p)==h,p
    checks={}
    CACHE.mkdir(exist_ok=True)
    for i,f in s.op.records(*s.op.SOURCES['065']):
        if i not in FOUR+LATE: continue
        xyz,cp,beams,t=g.returns(f,False)
        owner,vel=g.moving(f,xyz)
        for c in f.context.camera_calibrations:
            k=c.name
            if (i,k) not in PAIRS: continue
            name,rays,use=selected(i,k)
            ind,x,y,z,canvas=s.pre_mask(i,f,c,xyz,cp,t,vel)
            pixel=y*480+x
            a=np.lexsort((z,pixel))
            a=a[np.r_[True,np.diff(pixel[a])!=0]]
            checked=np.c_[x[a],y[a],z[a],owner[ind[a]],beams[ind[a]]]
            np.testing.assert_array_equal(checked[:,[0,1,3,4]],rays[:,[0,1,3,4]])
            dz=float(np.max(np.abs(checked[:,2]-rays[:,2])))
            assert dz<1e-9
            j=ind[a[use]]
            assert np.all(vel[j]==0) and np.array_equal(beams[j],rays[use,4])
            cameras=cp[j,:,0]==k
            assert cameras.any(1).all()
            obs=cp[j,np.argmax(cameras,1),1:].astype('d')
            K=np.asarray(V[i,CAM[k]]['K'])
            fx,fy,cx,cy,*dist=c.intrinsic
            native=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
            K2=np.diag([2.,2.,1.])@K
            np.testing.assert_allclose(K2,np.diag([960/c.width,640/c.height,1.])@native,atol=1e-8,rtol=0.)
            uv=cv2.undistortPoints(obs[:,None],native,np.array(dist),P=K2)[:,0]
            old=(canvas[a[use]]+[.5,38.5])/[832/480,555/320]-.5
            delta=float(abs(uv-2*old).max())
            assert delta<1e-8
            xy=rays[use,:2].astype(int)
            np.testing.assert_array_equal(np.floor(uv*.5+.5),xy)
            # Original CP pixel rounded to nearest image sample. The companion
            # mapping uses the rasterizer convention with centers at x+.5.
            fine=np.stack([np.floor(uv+.5),np.floor(uv)],axis=1).astype(int)
            assert ((fine>=0)&(fine<[960,640])).all()
            offsets=fine-2*xy[:,None]
            assert np.abs(offsets).max()<=1
            path=CACHE/(name+'.i8')
            payload=offsets.astype(np.int8).tobytes()
            if not path.exists():
                with path.open('xb') as fh: fh.write(payload)
            assert path.read_bytes()==payload
            checks[name]=dict(sha256=digest(path),raw=i,camera=CAM[k],n=len(xy),all_archived_rays=len(rays),
                              max_replay_depth_error_m=dz,max_uv_error_px=delta,
                              selected_beam_sha256=sha256(beams[j].astype('<i4').tobytes()).hexdigest(),
                              different_pixels=int(np.any(fine[:,0]!=fine[:,1],axis=1).sum()))
            print('reprojected',name,len(xy),delta,flush=True)
    assert len(checks)==len(PAIRS)
    return dict(original_tfrecord_sha256=s.op.SOURCES['065'][3],views=checks,cache=str(CACHE),
                inputs={str(p):h for p,h in PINS.items()})

D_15_SHA='299828f2e8a065087772c71a56d7d445286d2d227a1e056231bd4983c5c35bbd'
CHECK=REC/'depth_check.json'

def load_meta():
    m=data(CHECK)
    assert m['original_tfrecord_sha256']=='286c3b2f627234a85a67005589b577bf4358e9a6a947aef2c42587807d1a1912'
    assert m['inputs']=={str(p):h for p,h in PINS.items()}
    return m

def grids(m):
    rows={}
    for i,k in PAIRS:
        key,r,use=selected(i,k)
        obs=r[use]
        entry=m['views'][key]
        beam=obs[:,4].astype('<i4')
        assert (entry['raw'],entry['camera'],entry['n'])==(i,CAM[k],len(obs))
        assert entry['selected_beam_sha256']==sha256(beam.tobytes()).hexdigest()
        path=CACHE/(key+'.i8')
        assert entry['sha256']==digest(path)
        xy=obs[:,:2].astype(int)
        new=2*xy[:,None]+np.fromfile(path,dtype='i1').reshape(len(obs),2,2)
        assert (new>=0).all() and (new<[960,640]).all()
        K=np.asarray(V[i,CAM[k]]['K'])
        tr=np.asarray(V[i,CAM[k]]['T_source_world_from_camera'])[:3,:3]
        views={}
        for label,uv,scale in [('archive480',xy,1),('native',new[:,0],2),('raster',new[:,1],2)]:
            x,y=uv.T
            assert len(np.unique(y*480*scale+x))==len(obs)
            kr=np.diag([scale,scale,1])@K
            dirs=np.c_[x+.5,y+.5,np.ones_like(x)]@np.linalg.inv(kr).T@tr.T
            views[label]=dict(x=x,y=y,z=obs[:,2],beam=beam,dirs=dirs)
        rows[i,k]=views
    return rows

def load_fields(old):
    # Bind each diagnostic array to the corresponding checkpoint and camera clock.
    receipts={}
    hashes={}
    if old:
        meta=D15/'complete.json'
        assert digest(meta)=='fac4350fad276767862db119eb5cc7977847f6de0806d57c811c50181ca9a754'
        assert data(meta)['checkpoint']==D_15_SHA
        # Use identical D15 twice to exercise the common-domain and paired logic.
        labels=('D15',)
    else:
        labels=METHODS
        for n in labels:
            root=G/'hires'/n
            manifest=root/'manifest.json'
            f=data(manifest)
            assert f['checkpoint']==(D_15_SHA if n=='D15' else data(G/'15k/job/complete.json')['sha256'])
            assert f['source']==digest(A/'native_eval.py') and f['step']==15000
            assert f['label']==n and f['resolution']==[960,640] and len(f['files'])==117
            assert f['held']==list(range(4,199,5)) and f['views_sha']==PINS[VIEWS]
            receipts[n]=dict(checkpoint=f['checkpoint'],manifest=digest(manifest))
        assert receipts['D15']['checkpoint']!=receipts['H15']['checkpoint']
    for i,k in PAIRS:
        stem=f'{i:03}_{CAM[k]}'
        parts=[]
        for n in labels:
            if old:
                key=f'{i:03}_{k}'
                entry=data(meta)['views'][key]
                file=D15/(key+'.npz')
                assert entry['sha']==digest(file)
                shape=(320,480)
            else:
                file=G/'hires'/n/'depth'/(stem+'.npz')
                entry=data(file.with_suffix('.json'))
                assert entry['sha256']==digest(file) and entry['step']==15000
                assert entry['stem']==stem and entry['delete_a3_max']==0
                assert entry['camera']==CAM[k] and abs(entry['time']-V[i,CAM[k]]['model_timestamp'])<1e-6
                shape=(640,960)
                assert entry['shape']==list(shape)
                hashes[n+'/'+stem]=entry['sha256']
            with np.load(file,allow_pickle=False) as a:
                arrays={field:a[field] for cols in LAYERS.values() for field in cols}
            for field,x in arrays.items():
                assert x.shape==shape and np.isfinite(x).all()
                if 'alpha' in field: assert x.min()>=-1e-5 and x.max()<=1.0001
            parts.append(arrays)
        if old: parts.append(parts[0])
        yield (i,k),parts,receipts,hashes

def mean(x):
    return float(x.mean(dtype='d')) if x.size else None

def p95(x):
    return float(np.quantile(x,.95)) if x.size else None

def stack(items):
    return {k:np.concatenate([x[k] for x in items],axis=0) for k in items[0]}

def delta(qualified):
    a,b=qualified.T
    return dict(gain=int((~a&b).sum()),lost=int((a&~b).sum()),retained=int((a&b).sum()))

def camera(q):
    a,d,z=q['a'],q['dz'],q['z']
    coverage=a>=.5
    joint=coverage.all(1)
    tol=.15+.025*z[:,None]
    good=coverage&(abs(d)<=tol)
    out=dict(n=len(z),intersection=int(joint.sum()),by_method={},paired=delta(good))
    for j,label in enumerate(METHODS):
        err=abs(d[joint,j])
        out['by_method'][label]=dict(covered=int(coverage[:,j].sum()),coverage=mean(coverage[:,j]),
            accurate=int(good[:,j].sum()),hit_rate=mean(good[:,j]),hole=int((a[:,j]<.1).sum()),
            too_near=int((coverage[:,j]&(d[:,j]<-tol[:,0])).sum()),
            too_far=int((coverage[:,j]&(d[:,j]>tol[:,0])).sum()),
            own_mae_m=mean(abs(d[coverage[:,j],j])),joint_mae_m=mean(err),joint_p95_m=p95(err))
    return out

def cross(f,r):
    assert np.array_equal(f['beam'],r['beam'])
    hit=(f['a']>=.5)&(r['a']>=.5)
    valid=hit.all(1)
    x,y=f['dz'],r['dz']
    close=hit&(abs(x)<=.15+.025*f['z'][:,None])&(abs(y)<=.15+.025*r['z'][:,None])
    diff=x[:,:,None]*f['dirs'][:,None]-y[:,:,None]*r['dirs'][:,None]
    err=np.linalg.norm(diff,axis=2)
    out=dict(n=len(hit),intersection=int(valid.sum()),by_method={},paired=delta(close))
    for j,label in enumerate(METHODS):
        out['by_method'][label]=dict(covered=int(hit[:,j].sum()),coverage=mean(hit[:,j]),
            both_ok=int(close[:,j].sum()),hit_rate=mean(close[:,j]),
            disagreement_m=mean(err[valid,j]),p95_m=p95(err[valid,j]),
            joint_camera_mae_m=[mean(abs(d[valid,j])) for d in (x,y)])
    return out

def summarize(parts,detail):
    rows={}
    for tag in EXPECTED:
        group=[q for (i,k),q in parts.items() if tag==('late' if i in LATE else 'right' if k==3 else 'front')]
        rows[tag]=camera(stack(group))
        assert rows[tag]['n']==EXPECTED[tag]
    pairs=[]
    separate={}
    for i in FOUR:
        f,r=parts[i,1],parts[i,3]
        _,left,right=np.intersect1d(f['beam'],r['beam'],assume_unique=True,return_indices=True)
        aligned=tuple({k:v[idx] for k,v in q.items()} for q,idx in [(f,left),(r,right)])
        pairs.append(aligned)
        separate[str(i)]=cross(*aligned)
    paired=cross(stack([a for a,b in pairs]),stack([b for a,b in pairs]))
    assert paired['n']==890
    out=dict(groups=rows,inside_both=paired)
    if detail:
        out.update(by_raw={f'{i:03}_{k}':camera(q) for (i,k),q in parts.items()},cross_by_raw=separate)
    return out

def measure(m,old):
    maps=grids(m)
    domains=['archive480'] if old else ['native','raster']
    fields={domain:{k:{} for k in LAYERS} for domain in domains}
    for key,out,receipts,hashes in load_fields(old):
        for domain in domains:
            q=maps[key][domain]
            x,y=q['x'],q['y']
            for layer,(depth,alpha) in LAYERS.items():
                a=np.stack([r[alpha][y,x] for r in out],1)
                dz=np.stack([r[depth][y,x] for r in out],1)-q['z'][:,None]
                fields[domain][layer][key]=dict(q,a=a,dz=dz)
    scores={domain:{layer:summarize(parts,domain=='native' and layer=='static')
                    for layer,parts in v.items()} for domain,v in fields.items()}
    return scores,receipts,hashes

def replay(m):
    out=measure(m,True)[0]['archive480']['static']
    summary={k:dict(n=q['n'],**q['by_method']['D15']) for k,q in out['groups'].items()}
    summary['inside_both']=dict(n=out['inside_both']['n'],**out['inside_both']['by_method']['D15'])
    assert [summary[k]['accurate'] for k in EXPECTED]==[1699,4017,12806]
    assert summary['inside_both']['both_ok']==677 and summary['inside_both']['covered']==886
    assert out['inside_both']['paired']=={'gain':0,'lost':0,'retained':677}
    m.update(source=digest(__file__),status='PASS',reference480=summary,
             note='Static D15 only, identical method replay. Intersections here cover D15 alone.')
    write(CHECK,m)
    print('PASS_480_REPLAY',json.dumps(summary))

def score():
    m=load_meta()
    assert m['source']==digest(__file__) and m['status']=='PASS'
    out,receipts,hashes=measure(m,False)
    record=dict(source=m['source'],check=digest(CHECK),checkpoints=receipts,files=hashes,
        labels=list(METHODS),resolution=[960,640],primary=out['native'],sensitivity=out['raster'],
        protocol=['Use the old first-return static road selection and visibility, matched by raw and beam, with no replacement at 960.',
        'Primary sample uses the nearest undistorted Waymo CP observation floor(2 uv480 + 0.5). Sensitivity uses floor(2 uv480) for the rasterizer center convention.',
        'Global hit rate uses the fixed cohort. A hit requires alpha >= .5 and |delta Z| <= .15 + .025 Z in meters. Low alpha means missing coverage.',
        'Within-camera joint errors require both methods to cover the same rays. Cross errors require coverage from both methods in both cameras.',
        'Cross discrepancy is the mean norm of paired signed optical Z errors along each pixel center world ray with unit optical Z. This is not a 3D surface distance.',
        'Static is the primary layer. Visible and delete are composite render diagnostics on originally visible road only. These do not test newly revealed road behind a3.',
        'Four early views use raw 069, 079, 084, 094. The late right diagnostic uses 119, 134, 154, 174, 194. No late front reference exists in the historical cohort.'])
    write(REC/'depth_score.json',record)
    print('PASS_960',json.dumps(out['native']['static']['inside_both']))

if __name__=='__main__':
    mode,=sys.argv[1:]
    if mode=='check': replay(map_original())
    elif mode=='replay': replay(load_meta())
    elif mode=='score': score()
    else: raise ValueError(mode)

