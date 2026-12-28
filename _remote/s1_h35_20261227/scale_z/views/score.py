"""CPU-only readout for the shifted-world scaling stages, with the H20 readout as a regression fixture.
bash scale_z/views/score.sh check
bash scale_z/views/score.sh STAGE_LABEL /absolute/path/to/eval
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse,inspect,json,sys,tempfile
from pathlib import Path
import bindings as z
import numpy as np

OLD={'metrics':'f3860309213645b905d92345b22e057434e814d8ee129eb9a86f7b9753a3a06c',
     'photo':'fd3ed0c535468f9ae4aa1966fcee74568a33ebfddb8be7f3b8b7c048f857c62e',
     'road':'43bf1d40cd479f0b81666857e3680daf87902bfeab7ac690b083450a820a00db'}
H20_SHA='88f61cdb393248d49f190fd92de7a7cf04a8c9b346cb5f4f6504d0bba73de384'
def original(kind):
    p=z.EVAL/'records'/(kind+'_20000.json')
    assert z.sha(p)==OLD[kind]
    return z.read(p)
def patched(mod,old,new,**overrides):
    # Run the pinned function with only a root or method-label substitution.
    # Keep its source path and module globals intact, intercept writes in memory.
    source=inspect.getsource(mod.run)
    assert source.count(old)==1
    ns=dict(vars(mod),**overrides)
    exec(compile(source.replace(old,new),mod.__file__,'exec'),ns)
    return ns['run']
def readout(kind,mod,root,step):
    saved=[]
    expr={'metrics':"J/'eval'/tag",'photo':"W/HERE.parent.name/'eval'/tag"}[kind]
    fn=patched(mod,expr,'RENDER_ROOT',RENDER_ROOT=root,save=lambda unused,data:saved.append(data))
    fn(str(step))
    result,=saved
    assert result['manifest']==z.sha(root/'manifest.json')
    return result
def run(kind,tag,folder=None):
    check=folder is None and tag=='check'
    if check:
        folder=z.H20
        assert z.sha(folder/'manifest.json')==H20_SHA
        rec=z.read(folder/'manifest.json')
    else:
        assert folder is not None and folder.is_absolute() and z.tag_ok(tag) and tag!='check'
        rec=z.verify(folder,tag,full=True)
        assert rec['step'] in z.FORMAL and rec['formal']
    stage=rec['step']
    assert len(rec['files'])==117 and rec['views']==117 and set(rec['rays'])==set(z.rays)
    assert rec['optimizer_updates']==0 and rec['calibration_checkpoint']==z.H15
    assert rec['checkpoint']!=z.H15 and len(rec['checkpoint'])==64
    pin=z.sha(folder/'manifest.json')
    mod=z.mod('legacy_'+kind,z.EVAL/(kind+'.py'))
    if kind=='road':
        result=road(mod,folder,rec,check)
    else:
        result=readout(kind,mod,folder,stage)
    if check:
        prior=original(kind)
        reread=json.loads(json.dumps(result,allow_nan=False))
        assert reread==prior,[k for k in prior if reread.get(k)!=prior[k]]
        print(kind,'H20 reference exact',OLD[kind],flush=True)
    assert pin==z.sha(folder/'manifest.json')
    if kind=='metrics':
        result.update(detailed(mod,folder,rec,result,check))
        result['tag']=tag
    elif kind=='road':
        result['dual_reference']=dual_reference(mod,folder,check)
        result['inputs']['capture']=rec['source']
    else:
        result['trial']=tag
    if check:
        print('H20_CPU_SELF_CHECK_OK',kind,flush=True)
        return
    result.update(step=stage,tag=tag,status='PASS',checkpoint=rec['checkpoint'],source=z.sha(__file__),
            scorer=z.sha(mod.__file__),manifest_sha256=pin,capture=rec['source'],binding=rec['binding'],
            offsets=rec['offsets'],plan=rec['plan'],calibration_checkpoint=z.H15,optimizer_updates=0)
    assert not os.environ['CUDA_VISIBLE_DEVICES'] and pin==z.sha(folder/'manifest.json')
    dest=z.HERE/'records'/(kind+'_'+tag+'.json')
    z.save(dest,result)
    assert z.read(dest)['manifest_sha256']==pin
    print('SCORED',dest,dest.stat().st_size,z.sha(dest),flush=True)

def road(mod,root,rec,check):
    assert set(rec['depth'])=={mod.stem(i,k)+'.npz' for i,k in mod.ds.PAIRS}
    assert len(rec['road_terms'])+len(rec['road_absent'])==54
    assert rec['source']==z.sha((z.EVAL if check else z.HERE)/'capture.py')
    label='H' if check else 'Z'
    def bind(folder,tag):
        assert root==folder and str(rec['step'])==tag
        return rec,z.sha(root/'manifest.json')
    fn=patched(mod,"'H'+tag[:-3]",repr(label)+"+tag[:-3]",bind=bind)
    with tempfile.TemporaryDirectory(prefix='.score.',dir=z.HERE) as temp:
        dst=Path(temp)/'road.json'
        fn(str(rec['step']),root,dst)
        result=z.read(dst)
    assert result['status']=='PASS' and result['manifest_sha256']==z.sha(root/'manifest.json')
    return result
def dual_reference(mod,root,check):
    # Original H20 convention above stays fixed. Also rescore both readouts using
    # both witness fields. Thus a change of training coordinates cannot relabel
    # only one method's target or alter its original core mask.
    assert z.sha(z.B9/'clone/reveal_shift.py')=='0286124580093974cd049fa230f55883ef9b1efd86cc1c1fff37ff82ed44662c'
    d=z.mod('dual_reference',z.B9/'coord/dual_reference.py')
    r=d.r
    paths={'H15':mod.H15,'trial':root}
    blocks={k:{} for k in paths}
    seen=set()
    for group,i,c,core,pts in d.targets():
        assert (i,c) not in seen
        seen.add((i,c))
        for tag,path in paths.items():
            p=path/'depth'/f'{i:03}_{c}.npz'
            assert r.sha(p)==r.read(p.with_suffix('.json'))['sha256']
            with np.load(p,allow_pickle=False) as f:
                alpha,zmap=[f[n].reshape(320,2,480,2).transpose(0,2,1,3)[core].reshape(-1,4).astype(float)
                            for n in ('delete_alpha','delete_z')]
            block=pts+(alpha.mean(1),(alpha*zmap).sum(1)/np.maximum(alpha.sum(1),1e-12))
            blocks[tag].setdefault(group,[]).append(block)
    assert seen=={(i,mod.ds.CAM[k]) for i,k in mod.ds.PAIRS}
    results={k:{group:r.summarize(data) for group,data in v.items()} for k,v in blocks.items()}
    assert results['H15']==r.read(r.ROOT/'reveal_shift.json')['groups']
    for label,groups in results.items():
        assert {k:g['old']['n'] for k,g in groups.items()}==mod.GROUPS
        print('dual_reference',label,[groups[k]['new']['pass_count'] for k in mod.GROUPS],flush=True)
    ref=z.B9/'coord/records/dual_reference.json'
    if check and ref.is_file():assert z.read(ref)['results']['H20']==results['trial']
    return dict(source=z.sha(d.__file__),base=z.sha(r.__file__),offsets=z.PINS[z.OFFSET],results=results,
        protocol='Same fixed 480 a3 core and 2x2 pooled predictions evaluated against both original and Z-shifted training-supported proxies. Common refers to support in both projections. No measured deletion depth.')

def body(mod,root,rec):
    views={(row['raw'],row['camera']):row for row in z.read(z.VIEWS)}
    records=[]
    cv2=mod.cv2
    for i in (39,44,49,54):
        for c in z.CAM[:2]:
            row=views[i,c]
            for key in ('valid','instance','semantic'):
                assert z.sha(row[key])==row['input_sha256'][key]
            valid=cv2.imread(row['valid'],0)>0
            sem=np.load(row['semantic'],allow_pickle=False)
            mask=(cv2.imread(row['instance'],-1)==12)&valid&(sem>=13)&(sem<=18)
            y,x=np.where(mask)
            core=(cv2.erode(mask.astype('B'),np.ones((3,3),'B'))>0)[mask]
            assert len(y)>0 and core.any()
            key=f'{i:03}_{c}.npz'
            p=root/'body'/key
            assert z.sha(p)==rec['body'][key]
            with np.load(p,allow_pickle=False) as f:
                assert all(np.array_equal(f[k],a) for k,a in [('y',y),('x',x),('core',core)])
                a,o,s=[f[k].astype(float) for k in ('alpha','owner','static')]
            assert np.all(o+s<=a+.0001) and all(q.shape==x.shape and np.isfinite(q).all() for q in (a,o,s))
            def stats(m):
                return dict(n=int(m.sum()),owner=float(o[m].mean()),static=float(s[m].mean()),
                    owner_dominant=int((o[m]>=.5).sum()),static_dominant=int((s[m]>=.5).sum()),
                    covered=int((a[m]>=.5).sum()),weak=int((a[m]<.1).sum()))
            records.append(dict(raw=i,camera=c,body=stats(np.ones_like(core)),inner=stats(core)))
    return records
def detailed(mod,root,rec,result,check):
    # The H20 capture has no dedicated a11 masks. For the CPU test exercise
    # only this part on a separate D05 capture. No fixture rows are published.
    if check:
        path=z.J/'init_eval/D05'
        assert z.sha(path/'manifest.json')=='fdcb8fb6f52128fcc4c3b57ed80c86e1bff323d9257d9d88d2cf74e4af690033'
        masks=body(mod,path,z.read(path/'manifest.json'))
    else:masks=body(mod,root,rec)
    units=[r for r in result['rows'] if r.get('px') is not None]
    assert len(units)==48 and sum(r['usable'] for r in units)==6359 and len(masks)==8
    side={name:s for s,name in mod.m.SIDES.items()}
    old={r['name']:r for r in original('metrics')['rows']}
    camera={}
    def mean(x):return x.astype(float).mean(0).tolist() if len(x) else None
    for row in units:
        j=side[row['pair']]
        key=row['name']
        assert row['usable']==old[key]['usable']
        pair=[mod.zfields(folder,key,j) for folder in (mod.O/'H15',root/'rays')]
        fields=lambda f:np.stack([q[f] for q in pair],-1)
        gt=pair[0]['gt'][:,:,None]
        dz=fields('z')-gt
        covered=fields('alpha')>=.5
        tol=.15+.025*gt
        good=covered&(abs(dz)<=tol)
        assert good.all(1).sum(0).tolist()==[d['good'] for d in row['depth']]
        by_camera={}
        for n,c in enumerate((z.CAM[0],z.CAM[j-1])):
            both=covered[:,n].all(1)
            delta=dz[:,n]
            ok=good[:,n]
            own=fields('owner')[:,n]
            static=fields('static')[:,n]
            by_camera[c]=dict(n=len(ok),covered=covered[:,n].sum(0).tolist(),good=ok.sum(0).tolist(),
                joint=int(both.sum()),mae=mean(abs(delta[both])),bias=mean(delta[both]),
                early=(covered[:,n]&(delta<-tol[:,n])).sum(0).tolist(),
                late=(covered[:,n]&(delta>tol[:,n])).sum(0).tolist(),
                owner=mean(own),static=mean(static),owner_dominant=(own>=.5).sum(0).tolist(),
                static_dominant=(static>=.5).sum(0).tolist(),weak=(fields('alpha')[:,n]<.1).sum(0).tolist(),
                gain=int((~ok[:,0]&ok[:,1]).sum()),lost=int((ok[:,0]&~ok[:,1]).sum()))
        camera[key]=by_camera
    h20={}
    for sel in ('all','LF','FR','without_a19','a11'):
        group=[r for r in units if sel in ('all',r['pair'],r['actor']) or (sel=='without_a19' and r['actor']!='a19')]
        px=np.array([[old[r['name']]['px'][2],r['px'][2]] for r in group],float)
        usable=np.isfinite(px)
        both=usable.all(1)
        h20[sel]=dict(n=len(group),success=usable.sum(0).tolist(),paired=int(both.sum()),
            mean=mean(px[both]),p95=np.percentile(px[both],95,axis=0).tolist() if both.any() else None,
            gain=int((~usable[:,0]&usable[:,1]).sum()),lost=int((usable[:,0]&~usable[:,1]).sum()),
            residual=mean(np.asarray([[old[r['name']]['residual'][2],r['residual'][2]] for r in group])))
    assert camera['044_LF_a11']['CAM_FRONT_LEFT']['n']==51
    print('a11',camera['044_LF_a11']['CAM_FRONT_LEFT'],flush=True)
    return dict(camera_depth=camera,body=masks,body_sampling='a11 projected box with semantic vehicle intersection, 480 mask sampled at 960 even subpixel, inner uses 3x3 erosion. Trial only.',
        registration_H20=dict(source=OLD['metrics'],order=['H20','trial'],groups=h20))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind',choices=sorted(OLD))
    parser.add_argument('tag')
    parser.add_argument('folder',type=Path,nargs='?')
    args=parser.parse_args()
    run(args.kind,args.tag,args.folder)

