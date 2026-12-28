"""Build only the right-view D targets changed by the Z alignment. No model imports."""
from target_paths import *
cpu()
import ast,io,numpy as np,cv2
from types import SimpleNamespace
cv2.setNumThreads(1)
BASE=OLDER/'s1_directed_split_20261226'
PIN='4f03c1c7a46de0f10c5ff48c0edac7b58691a7c627f6bade5a8d20f61a7ce1e9'
HIST=read(check(BASE/'records/targets.json',PIN))
DIAG=read(B9/'clone/median_shift.json')
assert DIAG['target_sha']==PIN
CAM=HIST['camera']
CODE=check(BASE/'pixel.py',HIST['algorithm'])
assert sha(BASE/'build_targets.py')==HIST['source']
s=SimpleNamespace(tol=lambda z:.15+.025*z)
func,=[node for node in ast.parse(CODE.read_bytes()).body if isinstance(node,ast.FunctionDef) and node.name=='targets']
exec(compile(ast.Module(body=[func],type_ignores=[]),str(CODE),'exec'))
def packed(xyz,raws,i,v,area):
    if not area.any():return np.zeros((0,2),dtype='f')
    _,d=targets(xyz,raws,i,v,0.)
    pix=np.flatnonzero(area&(d>0))
    z=d.ravel()[pix]
    assert np.isfinite(z).all() and ((z>1)&(z<65)).all()
    return np.column_stack((pix,z)).astype('f')
def evaluate(z,uv,gt,where):
    valid=where[uv]
    err=abs(z[uv[valid]]-gt[valid])
    return np.stack([err,s.tol(gt[valid])],1)
def summarize(x):
    a=np.concatenate(x)
    return dict(n=len(a),correct=int((a[:,0]<=a[:,1]).sum()),mae_m=round(float(a[:,0].mean()),7),
                p95_m=round(float(np.quantile(a[:,0],.95)),7))
def generate(test):
    dz=offsets()
    masks=read(check(OLDER/'s1_side_audit_20261225/records/road.json',HIST['masks']))
    beams=read(check(OLDER/'s1_visibility_loss_20261225/records/rays.json',HIST['rays']))
    assert beams['actors'][2]==4 and beams['train_only'] and CAM=='CAM_FRONT_RIGHT'
    world=check(W/'s1_a3_visibility_20261225/world_support.npz',HIST['world'])
    with np.load(world,allow_pickle=False) as f:old,raws=f['xyz'],f['raws']
    assert old.shape==(1553725,3) and old.dtype==np.float64 and set(np.unique(raws))==set(TRAIN)
    cloud=old.copy();cloud[:,2]+=dz[raws]
    source=check(Path(read(D/'config_C.json')['front3_views']),'193e3c0afe11e9d551db21a22bf2f7697a6fcb7dc96e2943cd0b534cae2a69f4')
    def load(p):return {v['raw']:v for v in read(p) if v['camera']==CAM and v['raw'] in TRAIN}
    views=load(check(S/'views.json',VIEWS));base=load(source)
    assert set(views)==set(base)==set(TRAIN)
    for i in TRAIN:
        C=np.array(base[i]['T_source_world_from_camera'])
        C[2,3]+=dz[i]
        np.testing.assert_allclose(C,views[i]['T_source_world_from_camera'],atol=1.e-10,rtol=0.)
        assert views[i]['K']==base[i]['K'] and views[i]['instance']==base[i]['instance']
    root=O/'median_targets'
    if not test:root.mkdir(parents=True,exist_ok=True)
    pairs=[[],[]];allobs=[[],[]];common=[];rows={}
    samples=(30,65,93,122,198)
    for i in (samples if test else TRAIN):
        key=f'{i:03}_{CAM}.npy'
        v=views[i]
        mask=np.unpackbits(np.load(check(Path(masks['folder'])/key,masks['masks'][key]),allow_pickle=False)).reshape(320,480)>0
        label=check(Path(v['instance']),v['input_sha256']['instance'])
        area=mask&(cv2.imread(str(label),-1)==4)
        report=HIST['rows'][key]
        assert area.sum()==report['mask']
        prev=check(Path(HIST['folder'])/key,report['sha'])
        a=np.load(prev,allow_pickle=False)
        if test:np.testing.assert_array_equal(packed(old,raws,i,base[i],area),a)
        b=packed(cloud,raws,i,v,area)
        if test and i==30:assert not len(b)
        if not test:
            p=root/key
            if not len(a) and not len(b) and not area.any():
                if not p.is_symlink():p.symlink_to(prev)
                assert p.samefile(prev)
            elif not p.exists():
                tmp=p.with_suffix('.tmp.'+str(os.getpid()))
                with tmp.open('xb') as file:np.save(file,b,allow_pickle=False)
                os.replace(tmp,p)
            assert np.array_equal(np.load(p,allow_pickle=False),b)
        # Only after writing: check against direct training-depth samples.
        ref=np.load(check(Path(beams['folder'])/key,beams['rows'][key]['sha']),allow_pickle=False)
        ref=ref[ref[:,1]==2]
        uv=ref[:,0].astype(int);gt=ref[:,2]
        assert area.ravel()[uv].all()
        z=np.zeros((2,480*320),dtype='f')
        for j,arr in enumerate((a,b)):z[j,arr[:,0].astype(int)]=arr[:,1]
        both=(z>0).all(0)
        common.append(abs(z[0,both]-z[1,both]))
        for j in range(2):
            pairs[j].append(evaluate(z[j],uv,gt,both))
            allobs[j].append(evaluate(z[j],uv,gt,z[j]>0))
        e=allobs[1][-1]
        rows[key]=dict(raw=i,mask=int(area.sum()),n=len(b),direct=len(uv),shared=len(e),correct=int((e[:,0]<=e[:,1]).sum()),
                       sha=None if test else sha(p),same_grid_label_path=not area.any())
        if i%25==0 or test:print(i,len(a),len(b),len(e),flush=True)
    totals={key:sum(q[key] for q in rows.values()) for key in ('n','mask','direct','shared','correct')}
    totals.update(active=sum(r['n']>0 for r in rows.values()))
    diff=np.concatenate(common)
    audit=dict(paired=list(map(summarize,pairs)),all=list(map(summarize,allobs)),common=len(diff),
        changed_above_15cm=int((diff>.15).sum()),mode='sample' if test else 'full')
    print('MEDIAN',audit,flush=True)
    if test:
        assert any(len(x)>0 for x in common)
        return
    assert [HIST['totals']['n'],totals['n'],len(diff),totals['direct']]==DIAG['old_new_common_audit']
    assert audit['changed_above_15cm']==DIAG['common_dz_above15cm']
    assert audit['paired']==DIAG['paired'] and audit['all']==DIAG['all']
    totals['sha_manifest']=hashlib.sha256(''.join(v['sha'] for v in rows.values()).encode()).hexdigest()
    record=dict(folder=str(root),source=sha(__file__),base=PIN,camera=CAM,algorithm=sha(CODE),
         masks=HIST['masks'],world=HIST['world'],rays=HIST['rays'],offsets=OFF,views=VIEWS,train_only=True,
         steps=0,rows=rows,totals=totals,audit=audit,
         selection='160 training timestamps, source distance >=5 frames, one nearest per timestamp and pixel. D median support unchanged. Same-frame direct rays only audit targets after generation.')
    dest=O/'records/targets.json'
    save(dest,record)
    save(HERE/'records/median.json',dict(status='PASS',source=sha(__file__),offsets=OFF,views=VIEWS,
        manifest=sha(dest),totals=totals,audit=audit))
    print('PASS',dest,sha(dest))
if __name__=='__main__':
    assert sys.argv[1:] in (['check'],['build'])
    generate(sys.argv[1]=='check')

