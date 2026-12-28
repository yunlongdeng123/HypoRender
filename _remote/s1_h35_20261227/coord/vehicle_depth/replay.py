"""Read-only CPU all-depth alpha compositing. No training, checkpoint modification or image writing.
Use python -Bu layers.py STEP after audit.py STEP. Estimated CPU runs are checked against saved GPU rays.
"""
from audit import *
import gzip,ast,gc,time
from collections import defaultdict
from scipy.special import expit
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import torch
assert torch.get_num_threads()==1 and not torch.cuda.is_initialized()
PROJECT=HERE.parent/'guard/road_sparse.py'
assert sha(PROJECT)=='0a1f75adacdda558ebfb5a8a605c06108d39e05830106d409fcdbe44898b7312'
node,=[f for f in ast.parse(PROJECT.read_text()).body if isinstance(f,ast.FunctionDef) and f.name=='splats']
exec(compile(ast.Module([node],[]),str(PROJECT),'exec'),globals())
BASE=W/'s1_surface_20261226/D/runtime'
T=np.loadtxt(BASE/'inputs/transform_matrix.txt');fac=np.linalg.norm(T[:3,0])
assert sha(BASE/'inputs/transform_matrix.txt')==sha(b.R/'inputs/transform_matrix.txt')
perm=[1,2,3,0]
def restore(step,s):
    if s==0:
        path=W/b.B6.name/'15k/job/formal_SH/complete_015000.pt'
        rt=BASE;expected=b.H15;actual=15000
    else:
        rt=b.R
        meta=read(J/'scale_z'/str(step)/'eval/manifest.json')
        path=Path(meta['checkpoint_path']);expected=meta['checkpoint'];actual=step
    assert sha(path)==expected
    cfg=read(rt/'config_C.json')
    assert cfg['neg_fov'] is False and abs(cfg['editable_raster_unit_scale']*fac-1)<1e-6
    with path.open('rb') as f:compressed=f.read(2)==b'\x1f\x8b'
    with (gzip.open(path,'rb') if compressed else path.open('rb')) as f:
        state=torch.load(f,map_location='cpu',weights_only=False)
    assert state['step']==actual and state['method']=='SH' and not state['counters']['smoke']
    bank={k:v.numpy().copy() for k,v in state['bank'].items()}
    ids=list(cfg['dynamic_actor_ids'])
    assert bank['base_positions'].shape==(199,len(ids),3)
    residual=bank['residual'];assert residual.shape==(160,len(ids),6)
    delta=np.zeros((199,3),dtype='f') if s==0 else np.asarray(read(b.OFFSET)['delta_model'],dtype='f')
    bank['corr']=delta
    fields={}
    for name in ['static','dynamic']:
        st=state[name]
        fields[name]=dict(x=st[1].detach().numpy().copy(),sd=np.exp(st[4].detach().numpy())/fac,
                         op=expit(st[6].detach().numpy().reshape(-1)),q=st[5].detach().numpy().copy())
        if name=='dynamic':fields[name]['actor']=st[18].numpy().copy().ravel()
        else:fields[name]['lineage']=st[14]['sgcm_lineage_v1']['lineage_ids'].numpy().copy()
    del st,state;gc.collect()
    keys=[i for i in range(199) if i%5!=4]
    residuals=np.zeros((199,len(ids),6),'f')
    residuals[keys]=residual
    residuals[4::5]=.5*(residuals[3:198:5]+residuals[5::5])
    bank['r']=residuals
    v={(i['raw'],i['camera']):i for i in read(cfg['front3_views'])}
    info=dict(checkpoint=expected,config=sha(rt/'config_C.json'),renderer=sha(rt/'base_code/pair_render.py'),
              model=sha(rt/'base_code/editable_models.py'),views=sha(cfg['front3_views']))
    agents={}
    dyn=fields.pop('dynamic')
    assert set(dyn['actor'])<=set(ids)
    for j,t in enumerate(ids):
        idx=np.flatnonzero((dyn['actor']==t)&(dyn['op']>=1./255))
        agents[t]={k:value[idx] for k,value in dyn.items()}
    stat=fields['static']
    stat['size']=stat['sd'].max(1)
    # Scalar prefilter for gaussian projected support, independent of layer and beam GT.
    for actor in agents.values():actor['size']=actor['sd'].max(1)
    print('loaded',s,info['checkpoint'][:15],len(stat['x']),len(dyn['x']),flush=True)
    return dict(bg=stat,dyn=agents,bank=bank,views=v,ids=ids,cfg=cfg,info=info)
def actor_pose(state,v):
    a=state['bank'];cfg=state['cfg']
    time=max(0.,min(198.,(float(v['model_timestamp'])+1.98)/.02))
    lo=int(math.floor(time));hi=min(198,lo+1);w=time-lo
    def interp(key):return a[key][lo]*(1-w)+a[key][hi]*w
    corr=a['corr'][v['raw']]-interp('corr')
    pos=interp('base_positions')
    q=Rotation.from_quat(interp('base_quaternions')[:,perm])
    z=np.tanh(interp('r'))
    pos+=z[:,:3]*(cfg['editable_pose_translation_bound_m']*fac)
    small=Rotation.from_quat(np.c_[z[:,3:]*(math.radians(cfg['editable_pose_rotation_bound_deg'])/2),np.ones(len(z))])
    return pos+corr,q*small,a['available'][int(round(time))]
def samples(state,part,j,raw):
    v=state['views'][raw,b.CAM[j-1]]
    pose=T@v['T_source_world_from_camera'];pose[:3,:3]/=fac
    K=np.diag([2.,2.,1.])@v['K']
    pix=np.floor(part+.5).astype(int)
    # Conservative clipped-Jacobian bound for any orientation, including elongated Gaussians.
    f=K.diagonal()[:2];lim=1.3*np.array([480,320])/f
    bound=3.34*f.max()*np.sqrt(1+np.sum(lim**2))
    out=[]
    xmin,ymin=pix.min(0)-K[:2,2]+.5
    xmax,ymax=pix.max(0)-K[:2,2]+.5
    def project(a,matrix,offset,tag,q=None):
        model2cam=matrix@pose[:3,:3]/fac
        bias=(offset-pose[:3,3])@pose[:3,:3]/fac
        # Avoid full-size matrix products when checking the first bounding axis.
        x=a['x']
        z=x@model2cam[:,2]+bias[2];sx=x@model2cam[:,0]*f[0]+bias[0]*f[0]
        radius=a['size']*bound+1.84*np.abs(z)
        sel=np.flatnonzero((z>.2)&(a['op']>=1./255)&(sx+radius>=xmin*z)&(sx-radius<=xmax*z))
        if not len(sel):return
        y=(x[sel]@model2cam[:,1]+bias[1])*f[1]
        sel=sel[(y+radius[sel]>=ymin*z[sel])&(y-radius[sel]<=ymax*z[sel])]
        if not len(sel):return
        cam=x[sel]@model2cam+bias
        sub={k:a[k][sel] for k in ['q','sd','op']}
        if q is not None:
            sub['q']=(q*Rotation.from_quat(sub['q'][:,perm])).as_quat()[:,[3,0,1,2]]
        try:h,beam,weight,tile,depth=splats(sub,(cam,K,pose[:3,:3]),pix)
        except ValueError as e:
            if 'not enough values to unpack (expected 4, got 0)' in str(e):return
            raise
        if not tile.any():return
        indices=sel[h[tile]]
        lineage=a['lineage'][indices] if tag==0 else np.full(tile.sum(),-1)
        out.append((beam[tile],weight[tile],depth[tile],np.full(tile.sum(),tag),lineage))
    project(state['bg'],np.eye(3),np.zeros(3),0)
    pos,rot,available=actor_pose(state,v)
    for t,p,q,on in zip(state['ids'],pos,rot,available):
        if on:project(state['dyn'][t],q.as_matrix().T,p,t,q)
    ray,alpha,z,tags,orig=[np.concatenate(q) for q in zip(*out)]
    order=np.lexsort((z,ray))
    return ray[order],alpha[order],z[order],tags[order],orig[order]
def integrate(samples,gt,actor):
    beam,alpha,z,tags,orig=samples
    n=len(gt);tol=.15+.025*gt
    owner=tags==actor;static=tags==0;other=~(owner|static)
    near=static&(z<=10.)&(2*z<=gt[beam])
    early=static&(z<gt[beam]-tol[beam]);late=static&(z>gt[beam]+tol[beam])
    a={}
    keep={'all':np.ones(len(tags),bool),'solo':owner,'without_static':~static,'without_other':~other,
          'without_near':~near,'without_early':~early,'without_late':~late}
    for label,mask in keep.items():
        bw=beam[mask];w=alpha[mask];depth=z[mask]
        weights=np.zeros(len(w));start=np.r_[0,np.bincount(bw,minlength=n).cumsum()]
        for lo,hi in zip(start,start[1:]):
            if lo==hi:continue
            t=np.cumprod(1.-w[lo:hi]);k=int((t>=1.e-4).sum())
            if k:weights[lo:lo+k]=w[lo:lo+k]*np.r_[1,t[:k-1]]
        tot=np.bincount(bw,weights,minlength=n).astype(float)
        mass=np.bincount(bw,weights*depth,minlength=n)
        a[label+'_z']=mass/np.maximum(tot,1.e-6);a[label+'_alpha']=tot
        if label=='all':
            for key,which in [('owner',owner),('static',static),('other',other),('early',early),('late',late),
                              ('near',near),('local',static&~early&~late),('other_late',other&(z>gt[beam]+tol[beam]))]:
                a[key]=np.bincount(beam[which],weights[which],minlength=n)
                a[key+'_dz']=np.bincount(beam[which],weights[which]*(z[which]-gt[beam[which]]),minlength=n)/np.maximum(tot,1.e-6)
            assert np.max(abs(a['owner']+a['static']+a['other']-tot))<1.e-6
            # Record strongest origin for failing-beam static terms in each bin.
            for key,which in [('near',near),('late',late),('early',early)]:
                mass=np.abs(weights*(z-gt[beam]))*which
                m=np.zeros(n);np.maximum.at(m,beam,mass)
                selected=(mass>0)&(mass==m[beam])
                top=np.full(n,-1);top[beam[selected]]=orig[selected];a[key+'_origin']=top
    return a
def check(x,re,s,j):
    checks={}
    for src,name in [('z','all_z'),('alpha','all_alpha'),('owner','owner'),('static','static'),('solo_z','solo_z'),('solo_alpha','solo_alpha')]:
        e=abs(x[src][:,j,s,0]-re[name])
        if src in ['z','solo_z']:
            covered=x[src.replace('z','alpha')][:,j,s,0]>=.5;e=e[covered]
        checks[src]=[float(e.mean()),float(e.max())] if len(e) else None
    tgt=digest(x)
    for key,label in [('all','ok'),('solo','solo_ok')]:
        ok=(re[key+'_alpha']>=.5)&(abs(re[key+'_z']-x['gt'][:,j])<=.15+.025*x['gt'][:,j])
        checks[key+'_flip']=int((ok!=tgt[label][:,j,s]).sum())
    return checks
def packet(state,p,s):
    row,x,_=p;out=[];quality=[]
    for j,k in enumerate([1,int(x['side'][0])]):
        data=samples(state,x['uv'][:,j],k,row['raw'])
        a=integrate(data,x['gt'][:,j],int(x['tag'][0]))
        quality.append(check(x,a,s,j));out.append(a)
    return {k:np.stack([v[k] for v in out],1) for k in out[0]},quality

