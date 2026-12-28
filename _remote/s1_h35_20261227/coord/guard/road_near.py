"""CPU-only road test. Identical 890 archived held-out beam IDs as road5.py.
Use only active near optical-depth terms. No mutation of the scene or the original records.
"""
from cpu_data import *
from scipy.special import expit
from collections import defaultdict
import global_eval as g
sys.path.insert(0,str(HERE.parent))
import readout_coord as r
r.adapt()
import road5 as road
d=road.d
names=('D05','Z05')
q=read(HERE.parent/'records/road.json')
assert q['labels']==list(names) and q['source']==sha(road.__file__) and q['dependencies']['projection']==sha(d.CHECK)
arms=road.k.arms(SimpleNamespace(d05=J/'init_eval/D05'))
assert [a.manifest for a in arms]==q['manifests'] and [a.checkpoint for a in arms]==q['checkpoints']
d.METHODS=names
orig=q['visible']['primary']['static']
fac=g.fac
def inputs():
    grid=d.grids(d.load_meta());parts={}
    for i in d.FOUR:
        ans=[]
        for j in [1,3]:
            v=grid[i,j]['native'];x,y=v['x'],v['y']
            fields=[road.sample(p,i,d.CAM[j]) for p in arms]
            alpha=np.stack([p['static_alpha'][y,x] for p in fields],1)
            delta=np.stack([p['static_z'][y,x] for p in fields],1)-v['z'][:,None]
            ans.append(dict(v,a=alpha,dz=delta))
        common,idx,idy=np.intersect1d(*[v['beam'] for v in ans],assume_unique=True,return_indices=True)
        pair=[{k:u[ix] for k,u in v.items()} for v,ix in zip(ans,[idx,idy])]
        assert d.cross(*pair)==orig['cross_by_raw'][str(i)]
        for j,h in zip([1,3],pair):parts[i,j]=h
    assert d.cross(*[d.stack([parts[i,j] for i in d.FOUR]) for j in [1,3]])==orig['inside_both']
    return parts
def setup(tag):
    path,step,rt=g.entries[tag]
    mark=read(HERE/'results'/(tag+'.json'))
    assert mark['script']==sha(HERE/'global_eval.py') and mark['checkpoint_sha']==q['checkpoints'][names.index(tag)]
    views={(v['raw'],v['camera']):v for v in read(read(rt/'config_C.json')['front3_views'])}
    a=checkpoint(path,step,'SH',rt,extra=True)
    assert a['digest']==mark['checkpoint_sha'] and not a['smoke']
    a['op']=expit(a['op']);a['sd']=np.exp(a['sd'])/fac
    table=identity(rt)
    roots=np.flatnonzero(table['row']==148381)
    assert len(roots)<=1
    special=int(roots[0]) if len(roots) else -1
    if special>=0:assert table['raw'][special]==67
    if tag=='Z05':assert special==135177
    sources=dict(uid0=special,raw=67,row0=148381,n_family=int((a['lineage']==special).sum()))
    print(tag,sources,flush=True)
    return a,views,table,sources
def camera(tag,a,views,i,j):
    v=views[i,d.CAM[j]];ori=d.V[i,d.CAM[j]]
    pose=np.array(v['T_source_world_from_camera'])
    old=np.array(ori['T_source_world_from_camera'])
    old[2,3]+=dz[i] if tag=='Z05' else 0.
    assert np.allclose(pose,old,atol=1e-8,rtol=0.) and v['K']==ori['K']
    pose=T@pose;pose[:3,:3]/=fac
    x=a['xyz'];K=np.diag([2.,2.,1.])@v['K'];rot=pose[:3,:3]
    p=(x-pose[:3,3])@rot/fac
    return p,K,rot
def tracefn():
    src=(g.GROWTH/'probes.py').read_text()
    node,=[t for t in ast.parse(src).body if isinstance(t,ast.FunctionDef) and t.name=='project']
    fn=ast.get_source_segment(src,node)
    assert fn.count('trans*=cum[-1]')==1
    fn=fn.replace('trans*=cum[-1]', 'terms.append((idx,z[ix][mask],w,coeff));trans*=cum[-1]')
    ns=dict(np=np,Rotation=Rotation,defaultdict=defaultdict,terms=[])
    exec(fn,ns)
    return ns['project'],ns['terms']
trace,terms=tracefn()
def calc(a,part,cam,special,b):
    p,K,rot=cam
    s,q,op,lin,u=[a[k] for k in ('sd','q','op','lineage','uid')]
    ix=np.flatnonzero((p[:,2]>.2)&(p[:,2]<=10)&(op>=1/255))
    pts=np.c_[part['x'],part['y']].astype(float)
    terms.clear()
    m,hits,co,mass=trace(pts,part['z'],rot,s,q,op,lin,u,K,ix,p[ix])
    if terms:
        h,z,w,c=[np.concatenate(a) for a in zip(*terms)]
        assert np.array_equal(h,hits) and np.max(abs(mass-c.sum(0)))<1.e-6
    else:
        h=np.empty(0,dtype=int);z=np.empty(0);w=c=np.empty((0,len(pts)))
    goal=(lin[h]==special)
    family=c[goal].sum(0)
    alpha=part['a'][:,b].astype(float)
    front=(z[:,None]*c).sum(0)
    tail=(alpha-mass)/(1.-mass)
    tail_depth=(alpha*(part['dz'][:,b]+part['z'])-front)/(1.-mass)
    assert np.all((tail>=-1.e-4)&(tail<=1.001)),(tail.min(),tail.max())
    modes={}
    for label,include in [('all',np.ones(len(h),bool)),('minus_family',~goal),('minus_near',np.zeros(len(h),bool))]:
        weights=w[include];trans=np.vstack([np.ones(len(pts)),np.cumprod(1-weights,axis=0)])
        remain=trans[-1];a_new=1.-remain+remain*tail
        m_new=(trans[:-1]*weights*z[include,None]).sum(0)+remain*tail_depth
        dz_new=m_new/np.maximum(1.e-6,a_new)-part['z']
        if label=='all':
            assert np.max(abs(a_new-alpha))<1.e-6 and np.max(abs(dz_new-part['dz'][:,b]))<1.e-6
        modes[label]=(a_new,dz_new)
    return dict(mass=mass,focus=family,first_moment=front,transmitted=tail,modes=modes),m
def bundle(parts,run,raws,mode):
    bundles=[]
    for j in [1,3]:
        blocks=[]
        for i in raws:
            h=parts[i,j];layers=[run[tag][i,j]['modes'][mode] for tag in names]
            alpha,err=[np.stack(v,axis=1) for v in zip(*layers)]
            blocks.append(dict(h,a=alpha,dz=err,mass=np.stack([run[tag][i,j]['mass'] for tag in names],1),
                focus=np.stack([run[tag][i,j]['focus'] for tag in names],1)))
        bundles.append(d.stack(blocks))
    return bundles
def summarize(parts,run,raws):
    f,r=bundle(parts,run,raws,'all')
    hit=lambda p: (p['a']>=.5)&(abs(p['dz'])<=.15+.025*p['z'][:,None])
    close=hit(f)&hit(r);lost=close[:,0]&~close[:,1]
    ok=lambda p:(p['a']>=.5).all(1)
    joint=ok(f)&ok(r)
    result=dict(original=d.cross(f,r),methods={})
    for m,tag in enumerate(names):
        mass=np.stack([p['mass'][:,m] for p in (f,r)],1)
        focus=np.stack([p['focus'][:,m] for p in (f,r)],1)
        err=np.stack([p['dz'][:,m] for p in (f,r)],1)
        limits=np.stack([.15+.025*p['z'] for p in (f,r)],1)
        missing=np.stack([p['a'][:,m]<.5 for p in (f,r)],1)
        too_near=(err < -limits)&~missing
        too_far=(err > limits)&~missing
        def stats(t):
            return dict(n=int(t.sum()),any_near=int(np.any(mass[t]>0,axis=1).sum()),any_family=int(np.any(focus[t]>0,axis=1).sum()),
                family_gt_1pct=int(np.any(focus[t]>.01,axis=1).sum()),family_gt_5pct=int(np.any(focus[t]>.05,axis=1).sum()),
                near_mean=mass[t].mean(0).tolist() if np.any(t) else [],family_mean=focus[t].mean(0).tolist() if np.any(t) else [],
                signed_bias_m=err[t&joint].mean(0).tolist() if (t&joint).any() else [],
                uncovered=int(missing[t].any(1).sum()),covered_early=int((~missing[t].any(1)&too_near[t].any(1)).sum()),
                covered_late_only=int((~missing[t].any(1)&~too_near[t].any(1)&too_far[t].any(1)).sum()))
        result['methods'][tag]=dict(all=stats(np.ones(len(lost),bool)),lost=stats(lost))
    for mode in ['minus_family','minus_near']:
        a,b=bundle(parts,run,raws,mode)
        new=hit(a)&hit(b);metrics=d.cross(a,b)
        correction={}
        for m,tag in enumerate(names):
            k=close[:,m];t=new[:,m]
            err=np.stack([p['dz'][:,m] for p in (a,b)],1)
            correction[tag]=dict(restored=int((t&~k).sum()),new_losses=int((~t&k).sum()),restored_of_lost=int((lost&t).sum()),
                mae_initial_coverage_m=abs(err[joint]).mean(0).tolist(),mean_signed_initial_coverage_m=err[joint].mean(0).tolist())
        result[mode]=dict(prediction=metrics,changes=correction)
    return result
def main():
    parts=inputs()
    run={};roots={};source={}
    for tag in names:
        a,v,table,sources=setup(tag)
        source[tag]=sources;run[tag]={};roots[tag]={}
        for (i,j),part in parts.items():
            info,m=calc(a,part,camera(tag,a,v,i,j),sources['uid0'],names.index(tag))
            run[tag][i,j]=info
            roots[tag][f'{i:03}_{j}']=[dict(g.identify(k,table),weight=w) for k,w in sorted(m.items(),key=lambda t:-t[1])[:5]]
            print(tag,i,j,len(part['beam']),info['mass'].mean(),info['focus'].mean(),flush=True)
        del a,table;gc.collect()
    score={str(i):summarize(parts,run,[i]) for i in d.FOUR}
    all890=summarize(parts,run,d.FOUR)
    result=dict(script=sha(__file__),near_source=sha(g.GROWTH/'probes.py'),reference=sha(HERE.parent/'records/road.json'),checkpoints=q['checkpoints'],
        source=source,by_camera_top5=roots,by_raw=score,all890=all890,
        convention=['CPU-only near compositing with unchanged project() coefficients from growth/probes.py. Reconstruct exact archived scores before decomposition.',
        'Matched PLY row 148381 raw067, family includes all live representatives. Input order [CAM_FRONT, CAM_FRONT_RIGHT]. Camera depth Z in metres.',
        'Recompose estimated near prefix (0.2 < center Z <= min(10,Z_LiDAR/2)); remove either the matched lineage from that prefix or all prefix. Keep the implied background moments and recompute transmittance and coverage. This is an analytical approximation, not CUDA re-rendering or retraining.',
        'Errors on fixed 828 beams covered by all original captures are also reported. Newly uncovered beams are not excluded from hit counts.'])
    print('069',json.dumps(score['69']),flush=True)
    print('all',json.dumps(all890),flush=True)
    with (HERE/'road_near.json').open('x') as f:json.dump(result,f,indent=1,allow_nan=False);f.write('\n')
if __name__=='__main__':main()
