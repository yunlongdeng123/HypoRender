"""Read-only, independent beam matching and depth-tail bounds on D checkpoints."""
import os,sys,json
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
sys.dont_write_bytecode=True
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'geometry'))
from inputs import sha,read,m,ROOT,logs,REC,mass_pin,sp
assert __debug__
names=('D','10k','15k')
cams=('front','right')
prep,logs4=logs(('A',)+names)
ref=read(REC/'crossroad.json')['inside_both']
cal=next(p for p in sp.PINS if p.name=='views.json')
views={(r['raw'],r['camera']):r for r in read(cal)}
def readview(i,k):
    key=f'{i:03}_{k}'
    fields={}
    for n,log in zip(names,logs4[1:]):
        d=m.load(i,k,prep,[log])
        x,y,z,o,b=d['rays'].T
        x=x.astype(int);y=y.astype(int)
        valid=(o==0)&d['safe'][y,x]&((d['o'][y,x]==0)|d['added'][y,x])
        x,y,z,b=(a[valid] for a in (x,y,z,b))
        hit=d['added'][y,x]
        assert len(np.unique(b))==len(b)
        folder=ROOT[n]/'mass';file=folder/(key+'.npz')
        meta=read(folder/'receipt.json')
        assert meta['checkpoint']==log['checkpoint'] and meta['source']==mass_pin(n)
        desc=meta['rows'][key]
        assert sha(file)==desc['sha'] and desc['max_bin_relative_tol']<1
        with np.load(file,allow_pickle=False) as p:
            assert all(np.array_equal(p[k0],arg) for k0,arg in zip(('x','y','z','inside'),(x,y,z,hit)))
            a=p['alpha'].astype(float)
            assert abs(a-d['static_alpha'][y,x]).max()<5e-5
            dz=d['static_z'][y,x]-z
            # The two boundary bins are disjoint. A bin crossing the near
            # boundary appears in upper and early_hi, so subtract it once.
            eps=desc['closure']+1e-9
            low=np.maximum(0,a-p['early']-p['upper']-eps)
            high=np.minimum(a,a-p['early_hi']-p['lower']+eps)
            assert (high+1e-9>=low).all()
            for key0,arr in dict(alpha=a,dz=dz,early=p['early'],early_hi=p['early_hi'],
                      near=p['lower'],near_hi=p['upper'],back=low,back_hi=high).items():
                fields.setdefault(key0,[]).append(arr[hit])
        if n=='D':beam=b[hit];depth=z[hit]
        assert np.array_equal(b[hit],beam) and np.array_equal(z[hit],depth)
    out={k0:np.stack(v,1) for k0,v in fields.items()}
    out['z']=depth
    view=views[i,m.CAM[k]]
    tr=np.asarray(view['T_source_world_from_camera'])[:3,:3]
    out['ray']=np.c_[x[hit]+.5,y[hit]+.5,np.ones_like(x[hit])]@np.linalg.inv(np.asarray(view['K'])).T@tr.T
    return beam,out

def build():
    packs=[]
    for i in m.FOUR:
        (s,p),(t,q)=[readview(i,k) for k in (1,3)]
        ids,u,v=np.intersect1d(s,t,assume_unique=True,return_indices=True)
        out={k:np.stack((p[k][u],q[k][v]),1) for k in p}
        out['raw']=np.full(len(ids),i);packs.append(out)
    return {k:np.concatenate([p[k] for p in packs]) for k in packs[0]}
x=build()
raw=x['raw'];assert len(raw)==890
a=x['alpha'];dz=x['dz'];tol=(.15+.025*x['z'])[:,:,None]
err=x['ray'][:,:,None,:]*dz[:,:,:,None]
disagreement=np.linalg.norm(err[:,0]-err[:,1],axis=-1)
valid=a>=.5
ok=valid&(abs(dz)<=tol)
both=ok.all(1)
near=(x['near']>=.5).all(1)
near_hi=(x['near_hi']>=.5).all(1)
def n(y):return int(y.sum())
def times(y):return {str(i):n(y&(raw==i)) for i in m.FOUR}
def avg(t):return float(np.mean(t)) if len(t) else None
def stat(c,j,y):
    def get(k):return x[k][y,c,j]
    z=get('dz');alpha=get('alpha')
    out=dict(n=n(y),signed_m=avg(z),mae_m=avg(abs(z)),alpha=avg(alpha),near50=n(get('near')>=.5))
    for k in ('early','near','back'):
        bounds=[get(k),get(k+'_hi')]
        out[k]=[avg(v) for v in bounds]
        out[k+'_share']=[avg(v/np.maximum(alpha,1e-8)) for v in bounds]
    return out

def change(c,i,j,y):
    out=dict(n=n(y),raw=times(y),before=stat(c,i,y),after=stat(c,j,y))
    for k in ('early','near','back'):
        lo=x[k][y,c];hi=x[k+'_hi'][y,c];alpha=a[y,c].clip(min=1e-8)
        out[k+'_confirmed']=dict(up=n(lo[:,j]>hi[:,i]+1e-5),down=n(hi[:,j]<lo[:,i]-1e-5),
            share_up=n(lo[:,j]/alpha[:,j]>hi[:,i]/alpha[:,i]+1e-5),
            share_down=n(hi[:,j]/alpha[:,j]<lo[:,i]/alpha[:,i]-1e-5))
    more=x['early'][y,c,j]>x['early_hi'][y,c,i]+1e-5
    less=x['back_hi'][y,c,j]<x['back'][y,c,i]-1e-5
    out['early_up_back_down']=n(more&less)
    return out

def pair(i,j):
    lost=both[:,i]&~both[:,j]
    gain=~both[:,i]&both[:,j]
    out=dict(lost=n(lost),gained=n(gain),lost_raw=times(lost),gained_raw=times(gain),
        lost_weak=n(lost&~valid[:,:,j].all(1)),lost_near50_after=n(lost&near[:,j]),
        lost_near50_before=n(lost&near[:,i]),lost_near50_new=n(lost&near[:,j]&~near[:,i]),
        lost_near50_possible=n(lost&near_hi[:,j]),near50_gain=n(near[:,j]&~near[:,i]),
        near50_loss=n(near[:,i]&~near[:,j]),lost_both_views=n(lost&~ok[:,:,j].any(1)))
    common=valid[:,:,i].all(1)&valid[:,:,j].all(1)
    def split(group):
        mask=common&group
        return dict(n=n(mask),before=avg(disagreement[mask,i]),after=avg(disagreement[mask,j]),
                    contribution_m=float(np.sum(disagreement[mask,j]-disagreement[mask,i])/n(common)))
    out['disagreement']={k:split(mask) for k,mask in dict(common=common,lost=lost,gain=gain,
        kept=both[:,i]&both[:,j],never=~both[:,i]&~both[:,j]).items()}
    row=out['disagreement']['common']
    assert row['n']==ref['pairs'][names[i]+names[j]]['n']
    assert np.allclose([row['before'],row['after']],ref['pairs'][names[i]+names[j]]['disagreement_m'],rtol=0,atol=1e-10)
    out['near50_new_and_ok_after']=n(~near[:,i]&near[:,j]&both[:,j])
    out['near50_new_and_not_ok_after']=n(~near[:,i]&near[:,j]&~both[:,j])
    for c,cam in enumerate(cams):
        fail=lost&~ok[:,c,j]
        f=out[cam]=dict(all_lost=change(c,i,j,lost),failing=change(c,i,j,fail))
        f['weak']=n(fail&~valid[:,c,j])
        f['all_beams']=change(c,i,j,raw>0)
        for direction,side in (('too_far',1),('too_near',-1)):
            select=fail&valid[:,c,j]&(dz[:,c,j]*side>tol[:,c,0])
            block=f[direction]=change(c,i,j,select)
            # For an out-of-band mean, bound the mean lever arm of that
            # side's tail beyond the tolerance boundary. No assumption
            # on the distribution of mass within accepted or edge bins.
            excess=dz[select,c,j]*side-tol[select,c,0]
            lim=x['back_hi' if side==1 else 'early_hi'][select,c,j]
            block['excess_m']=avg(excess)
            if len(lim):
                assert np.min(lim)>0
                bound=excess*a[select,c,j]/lim
                block['tail_offset_lower_bound_median_m']=float(np.median(bound))
                block['tail_offset_lower_bound_mean_m']=avg(bound)
                block['near_up_and_tail_up']=n((x['near'][select,c,j]>x['near_hi'][select,c,i]+1e-5)&
                    (x['back' if side==1 else 'early'][select,c,j]>x['back_hi' if side==1 else 'early_hi'][select,c,i]+1e-5))
    return out

per={}
for j,name in enumerate(names):
    rec=ref['by_method'][name]
    assert rec['both_ok']==n(both[:,j]) and rec['covered']==n(valid[:,:,j].all(1))
    assert rec['near_50']==[n(near[:,j]),n(near_hi[:,j])]
    per[name]=dict(covered=rec['covered'],both_ok=n(both[:,j]),both_ok_raw=times(both[:,j]),near50=rec['near_50'],
       ok_without_near50=n(both[:,j]&~near[:,j]),near50_not_ok=n(near[:,j]&~both[:,j]),ok_and_near50=n(near[:,j]&both[:,j]),
       **{cam:stat(c,j,raw>0) for c,cam in enumerate(cams)})
pairs={names[i]+names[j]:pair(i,j) for i,j in [(0,1),(1,2),(0,2)]}
result=dict(source=sha(__file__),baseline=sha(REC/'crossroad.json'),checkpoints={k:r['checkpoint'] for k,r in zip(names,logs4[1:])},
    unit='890 matching held-out static road beams inside the conflict mask of both cameras. Pool by beam.',
    definitions=dict(near='Effective mass within optical Z tolerance +/- (0.15 + 0.025z) m. Lower and upper are bin bounds.',
        early='Mass before the tolerance band.',back='Mass beyond it. Bounds use disjoint edge bins and measured closure error.',
        share='Mass divided by total opacity for the ray. Raw mass and shares averaged over selected beams.',
        lost='Both views were accurate and alpha >=0.5, at least one no longer passes. Per-view failures may overlap.',
        disagreement='Mean Euclidean separation of world-projected signed depth errors. Contribution = group sum of changes divided by total pair-covered beam count.',
        confirmed='Conservative lower at one step exceeds upper at the other by >1e-5. No causality or significance test.',
        tail_offset='For each out-of-band mean, excess beyond boundary times alpha divided by maximum feasible tail mass. A lower bound on the mean offset of that tail beyond the boundary. Exact distances unavailable.'),
    by_raw=times(raw>0),steps=per,pairs=pairs)
(HERE/'mass_tail.json').write_text(json.dumps(result,allow_nan=False,indent=1)+'\n')
for k,t in pairs.items():
 print(k,{key:v for key,v in t.items() if key not in cams})
 for cam in cams:
    for typ in ('too_far','too_near'):
        u=t[cam][typ]
        print(cam,typ,u['n'],u['raw'])
        if u['n']>8:print(u)
