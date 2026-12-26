"""Passive 384-bin held-out optical-Z intervals. Does not consume training targets or change color/geometry."""
import numpy as np,hashlib,json,os,sys
from pathlib import Path
W=Path('/root/autodl-tmp/_wsjob')
A=Path(__file__).resolve().parent
H=W/'s1_a3_visibility_20261225'
G=W/A.name
PREF=A.parent/H.name/'records/pre.json'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def paths():
    assert sha(PREF)=='052d6ae541c61c38be29280856ba7e92cdc73b3159a0144fcaf8dda340640bea'
    prep=read(PREF)
    for i in (69,79,84,94,119,134,154,174,194):
        for k in ([1,3] if i<100 else [3]):
            key=f'{i:03}_{k}'
            path=H/'pre'/(key+'.npz')
            assert sha(path)==prep['views'][key]['sha']
            with np.load(path,allow_pickle=False) as g:
                x,y,z,owner,_=g['rays'].T
                x=x.astype(int);y=y.astype(int)
                valid=(owner==0)&g['added'][y,x]
                ref=(owner==0)&g['safe'][y,x]&(g['o'][y,x]==0)
                assert not (valid&ref).any() and valid.any()
                use=valid|ref
                yield i,key,prep['views'][key]['camera'],x[use],y[use],z[use],valid[use]
def measure(b,name,digest):
    import torch
    from pair_render import raster
    dst=G/name/'mass'
    if (dst/'receipt.json').exists():raise FileExistsError(dst)
    dst.mkdir(parents=True,exist_ok=True)
    out={}
    with torch.no_grad():
        for i,key,c,x,y,z,inside in paths():
            cam=b.scene.get_physical(i,c)
            pkg=b.render(cam,aux=True)
            S=b.states(cam)[0]
            # Held-out evaluation is independent of the training binning. Conservative lower
            # bound and feasible upper bound on actual weight contributed in the tolerance.
            delta=.15+.025*z
            lo=z-delta;hi=z+delta
            n=24*16
            edge=6*np.expm1(np.linspace(np.log1p((lo.min()-.01)/6),np.log1p((hi.max()+.01)/6),n-1))
            edges=torch.as_tensor(edge,dtype=torch.float32,device='cuda')
            bounds=edges.cpu().numpy().astype(float)
            low=np.r_[-np.inf,bounds];high=np.r_[bounds,np.inf]
            ids=torch.bucketize((S['features'][:,-2]/b.scale).contiguous(),edges,right=True)
            rc=torch.as_tensor(y*480+x,dtype=torch.long,device='cuda')
            pieces=[]
            tmp=dict(S,colors_precomp=torch.zeros_like(S['means3D']),shs=None)
            bins=ids[:,None]%24
            for p in range(16):
                ft=S['features'].new_zeros((len(ids),24))
                ft.scatter_(1,bins,((ids//24==p)*S['features'][:,-1])[:,None])
                tmp['features']=ft
                _,f,_,_=raster(cam,b.args,b.static.active_sh_degree,tmp,retain=False)
                pieces.append(f.flatten(1).index_select(1,rc))
            m=torch.cat(pieces,0).cpu().numpy().astype('d')
            a=pkg['static_alpha'].flatten().index_select(0,rc).cpu().numpy()
            cerr=float(np.abs(m.sum(0)-a).max())
            assert cerr<.00005 and np.isfinite(m).all(),cerr
            near=(m*((low[:,None]>=lo)&(high[:,None]<=hi))).sum(0)
            possible=(m*((high[:,None]>lo)&(low[:,None]<=hi))).sum(0)
            early=(m*(high[:,None]<=lo)).sum(0)
            maybe=(m*(low[:,None]<lo)).sum(0)
            assert np.all(near<=possible+1e-9) and np.all(early<=maybe+1e-9)
            p=dst/(key+'.npz')
            np.savez(p,x=x,y=y,z=z,inside=inside,lower=near,upper=possible,early=early,early_hi=maybe,alpha=a)
            out[key]=dict(sha=sha(p),n=len(z),region=int(inside.sum()),closure=cerr,max_bin_relative_tol=float((np.diff(bounds)/(.15+.025*bounds[:-1])).max()))
            print('mass',name,key,out[key]['n'],cerr,flush=True)
    (dst/'receipt.json').write_text(json.dumps(dict(name=name,checkpoint=digest,source=sha(__file__),rows=out),indent=1))
def baseline(name):
    import torch,fcntl
    from types import SimpleNamespace
    n={'A':'s1_road_fov_20261225','B':'s1_median_seam_20261226'}[name]
    sys.path.insert(0,str(A.parent/n))
    import isolate as iso
    from source_transform import reset
    root,r=iso.setup('road')
    assert iso.verify('road')=={'A':'b630f2b19fa00fa47ce00239f82111d82468f7855ced09795ce08bedab3d55a0','B':'92490e2697e92bba6d4d2acf946434fefe3e44e64b945531eff533f2d9562e53'}[name]
    p=root/'job/formal_SH/complete_005000.pt'
    assert iso.sha(p)==read(root/'job/complete.json')['sha256']
    sys.path.insert(0,str(r/'code'))
    import train
    from phase_barrier import phase
    torch.set_num_threads(2)
    if name=='A':
        sys.path.insert(0,str(A.parent/'s1_median_seam_20261226'))
        import compact_io
        compact_io.install()
    cli=SimpleNamespace(method='SH',phase='formal',until=5000,resume=str(p),shared=False,evaluate_only=True,
         shadow_objective='domain',shadow_geometry='R',checkpoint_only=True,full_interface=False)
    load=G/name/'load';load.mkdir(exist_ok=True,parents=True)
    with iso.L.LOCK.open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:scene,b,_,counts,_,step,_=train.setup(cli,load,write_restore_probe=False)
        finally:reset('road','mass_'+name+'_'+Path('/proc/sys/kernel/random/boot_id').read_text().strip())
        assert step==5000 and not counts['smoke'] and not b.args.neg_fov
        with torch.no_grad(),phase(True,'surface_probe'):
            measure(b,name,iso.sha(p))
            if name=='B':
                sys.path.insert(0,str(A))
                from appearance.capture import run
                run(b,iso.sha(p),root/'job/holdout',G/name/'appearance')
if __name__=='__main__':baseline(sys.argv[1])
