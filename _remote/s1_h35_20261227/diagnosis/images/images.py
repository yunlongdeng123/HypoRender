"""CPU appearance diagnostics; frozen matched beams and production 832x480 canvas."""
from pathlib import Path
import os,sys,inspect,json
os.environ['CUDA_VISIBLE_DEVICES']=''
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent;B=HERE.parents[1]
sys.path[:0]=[str(B/'scale_z/views'),str(B/'eval')]
import bindings as z
from bindings import read,save,sha
# Import the production scoring module by file to avoid confusing it with the unrelated score.py.
r=z.mod('score_physical',B/'eval/metrics.py')
a=r.a;m=r.m
np=r.np;cv2=r.cv2;cv2.setNumThreads(1)
J=z.J
OM=r.O/'omni'
assert sha(OM/'complete.json')=='4e53f8878aae5f8788daa05a50dc9b7795d305979792434d2648350ee7ef7f89'
assert sha(a.__file__)==r.sc.PINS[m.V/'alignment.py'] and sha(r.O/'ref/index.json')==z.PINS[z.REF]
om={ (t['raw'],t['camera']):t for t in read(OM/'complete.json')['rows']}
reg=read(r.B/'records/registration.json')
VIEWS={(v['raw'],v['camera']):v for v in read(z.VIEWS)}
GT=read(r.G/'rgb/manifest.json')
labels=('real','Z','Omni')
def data(stage):
 root=J/'scale_z'/str(stage)
 folder=root/'eval'
 path=B/'scale_z/views/records'/f'metrics_{stage}.json'
 ref=read(path)
 cert=read(folder/'manifest.json')
 assert ref['step']==cert['step']==stage and ref['status']==cert['status']=='PASS'
 assert ref['checkpoint']==cert['checkpoint'] and ref['manifest_sha256']==sha(folder/'manifest.json')
 assert cert['resolution']==[960,640] and cert['calibration_checkpoint']==z.H15
 if (root/'evaluated.json').exists():assert sha(path)==read(root/'evaluated.json')['metric_files']['metrics']
 target=[t for t in ref['rows'] if t['actor'] in ('a3','a17') and t.get('px') is not None]
 assert len(target)==10 and all(t['pair']=='FR' for t in target)
 return folder,cert,path,target
def load(folder,cert,t):
 name=t['name'];i=t['raw'];q=[];img=[]
 for j in (1,3):
    c=m.CAM[j];stem=f'{i:03}_{c}';u=stem+'.png';k=name+f'_{j}.npz'
    gt='holdout/physical/'+stem+'.u8'
    assert sha(r.G/'rgb'/gt)==GT[gt] and sha(r.O/'ref'/k)==z.rays[k]
    real=np.fromfile(r.G/'rgb'/gt,dtype=np.uint8).reshape(640,960,3)[:,:,::-1].copy()
    rgb=[real,r.rd(folder/'corrected'/u,cert['files'][u]['corrected']),r.rd(OM/'renders'/u,om[i,c]['sha256'])]
    img.append({key:r.canvas(im) for key,im in zip(labels,rgb)})
    with np.load(r.O/'ref'/k) as f:q.append({n:f[n] for n in f.files})
 assert np.array_equal(q[0]['beam'],q[1]['beam']) and np.array_equal(q[0]['valid'],q[1]['valid'])
 assert np.array_equal(q[0]['valid'],a.valid(q[0]['canvas'])&a.valid(q[1]['canvas']))
 return q,img

def wide(R):
 ns=dict(vars(a));Y,X=np.mgrid[-R:R+1,-R:R+1]
 ns.update(R=R,X=X,Y=Y,GRID=np.stack([X,Y],2).astype('f'))
 for fn in [a.valid,a.patches,a.peak]:exec(inspect.getsource(fn),ns)
 return type('Wide',(),ns)
wa=wide(16)
def norm(x):return float(np.linalg.norm(x))
def simple(v):
 return float(np.mean(v,dtype=float)) if len(v) else None
def gray_stats(pat):
 x=pat[len(pat)//2]
 rms=float(np.sqrt(np.mean(((pat[145]-pat[143])**2+(pat[161]-pat[127])**2)/4)))
 return dict(sd=float(x.std()),rms=rms)
def peak(f,g,fn,full):
 out=r.info(fn.peak(f,g))
 if full:
    base=f[len(f)//2].astype(float)
    base-=base.mean()
    c=g.astype(float);c-=c.mean(axis=1,keepdims=True)
    cost=((c@base)/(np.linalg.norm(c,axis=1)*np.linalg.norm(base)+1e-9)).reshape(fn.X.shape)
    j,i=np.unravel_index(cost.argmax(),cost.shape)
    assert abs(float(cost[j,i])-out['peak'])<1.e-10
    allowed=(abs(fn.X-fn.X[j,i])>2)|(abs(fn.Y-fn.Y[j,i])>2)
    y,x=np.unravel_index(np.argmax(np.where(allowed,cost,-np.inf)),cost.shape)
    plateau=(cost>cost.max()-.015)
    components=cv2.connectedComponents(plateau.astype('B'),8)[0]-1
    local=(cost==cv2.dilate(cost,np.ones((3,3),'B')))&allowed
    out.update(alternative=fn.GRID[y,x].tolist(),near_best=int(plateau.sum()),
        near_components=components,second_local_peak=float(cost[local].max()) if local.any() else None,
        at_zero=float(cost[fn.R,fn.R]))
 return out
def detail(f,g,fn=a,full=False):
 d=peak(f,g,fn,full);rev=peak(g,f,fn,full)
 vec=(np.array(d['xy'])-rev['xy'])/2.
 px=.5*(norm(d['xy'])+norm(rev['xy']))
 ok=d['ok'] and rev['ok']
 v=dict(ok=ok,px=px if ok else None,xy=vec.tolist() if ok else None,closure=norm(np.array(d['xy'])+rev['xy']))
 if full:v.update(f=d,r=rev)
 else:v.update(why=sorted(set(d['why']+rev['why'])))
 return v
def compare(patch,valid,fn=a,full=False,mix=False):
 out=dict(n=int(valid.sum()))
 if valid.sum()<30:return out
 f,s=[{l:p[:,valid] for l,p in z.items()} for z in patch]
 out['cross']={l:detail(f[l],s[l],fn,full) for l in labels}
 out['same']={l:[detail(f['real'],f[l],fn,full),detail(s['real'],s[l],fn,full)] for l in labels[1:]}
 if mix:
    out['mixed']={l+'_'+v:detail(f[l],s[v],fn) for l in labels for v in labels if l!=v}
 return out
def samplemask(mask,xy):
 pts=(xy+[.5,38.5])/[832/480,555/320]-.5
 x,y=np.floor(pts+.5).astype(int).T
 assert ((x>=0)&(x<480)&(y>=0)&(y<320)).all()
 return mask[y,x]
def evidence(folder,cert,t,q):
 depth=[];owner=[];covered=[];masks=[];inside=[];boxes=[];target=[]
 for j,h in zip((1,3),q):
    i=t['raw'];c=m.CAM[j];stem=f'{i:03}_{c}';name=t['name']+f'_{j}.npz'
    v=VIEWS[i,c]
    for key in ('valid','semantic','instance'):assert sha(v[key])==v['input_sha256'][key]
    body=(cv2.imread(v['instance'],-1)==h['tag'])&np.isin(np.load(v['semantic']),np.arange(13,19))&(cv2.imread(v['valid'],0)>0)
    masks.append(body)
    assert samplemask(body,h['canvas']).all()
    interior=cv2.distanceTransform(body.astype('B'),cv2.DIST_C,3)
    inside.append(samplemask(interior,h['canvas']))
    y,x=np.where(body)
    boxes.append(dict(raw_mask_xyxy_480=[int(x.min()),int(y.min()),int(x.max()),int(y.max())],
        beam_xyxy_960=np.r_[h['uv'].min(0),h['uv'].max(0)].tolist(),
        registered_xyxy_832=np.r_[h['canvas'][h['valid']].min(0),h['canvas'][h['valid']].max(0)].tolist()))
    assert sha(folder/'rays'/name)==cert['rays'][name]
    xy=np.floor(h['uv']+.5).astype(int)
    x,y=xy.T
    path=OM/'renders'/(stem+'.npz')
    assert sha(path)==om[i,c]['npz_sha256']
    with np.load(folder/'rays'/name) as d,np.load(path) as o:
        alpha=np.stack([d['alpha'][:,0],o['opacity'][y,x]],1)
        pred=np.stack([d['z'][:,0],o['depth'][y,x]],1)
        own=d['owner'][:,0]
        own_static=d['static'][:,0]
        use=h['valid']
        target.append(dict(mean_owner=float(own[use].mean()),owner_dominant=int((own[use]>=.5).sum()),
            mean_static=float(own_static[use].mean()),static_dominant=int((own_static[use]>=.5).sum())))
    good=(alpha>=.5)&(abs(pred-h['z'][:,None])<=.15+.025*h['z'][:,None])
    depth.append(good);owner.append(own>=.5);covered.append(alpha>=.5)
 valid=q[0]['valid']
 d=depth[0]&depth[1];c=covered[0]&covered[1]
 assert int(d[valid,0].sum())==t['depth'][1]['good']
 stats=dict(depth_order=['Z','Omni'],depth_pass=d[valid].sum(0).tolist(),covered=c[valid].sum(0).tolist(),owner=target)
 return masks,np.minimum(*inside),owner[0]&owner[1],d.all(1),stats,boxes
def scope(x,y,images,fn):
 return [{l:fn.patches(a.gray(im),xy) for l,im in obj.items()} for obj,xy in zip(images,[x,y])]
def dense(images,mask):
 # Independent all-visible vehicle pixels from the real semantic mask, uniform 2x sampling.
 y,x=np.where(mask)
 pts=(np.c_[x,y]+.5)*[832/480,555/320]-[.5,38.5]
 pts=pts[a.valid(pts)]
 if len(pts)>2200:pts=pts[np.linspace(0,len(pts)-1,2200,dtype=int)]
 if len(pts)<30:return {'n':len(pts)}
 patches={l:a.patches(a.gray(im),pts) for l,im in images.items()}
 return dict(n=len(pts),**{l:detail(patches['real'],patches[l]) for l in labels[1:]})
def color_sections(xy,images,subsets):
 colors=[{l:m.interp(im,t) for l,im in obj.items()} for obj,t in zip(images,xy)]
 f,s=colors
 def one(l,idx):
    df=f[l][idx]-f['real'][idx]; ds=s[l][idx]-s['real'][idx]
    diff=f[l][idx]-s[l][idx]
    rec=dict(rgb_mae=simple(abs(diff)),residual=simple(abs(df-ds)),to_real_mae=[simple(abs(df)),simple(abs(ds))])
    if idx.any():
        rec['residual_bias_rgb']=(df-ds).mean(0)[::-1].tolist()
        rec['to_real_bias_y']=[simple(d@np.array([.114,.587,.299])) for d in [df,ds]]
    return rec
 return {key:dict(n=int(mask.sum()),**{l:one(l,mask) for l in labels}) for key,mask in subsets.items()}

def analyze(folder,cert,t):
 q,im=load(folder,cert,t)
 masks,distance,own,dp,vis,boxes=evidence(folder,cert,t,q)
 v=q[0]['valid'];n=len(v)
 assert n==t['n'] and int(v.sum())==t['usable']
 pts=[h['canvas'] for h in q]
 x,y=[p[v] for p in pts]
 assert np.all(x[:,0]>720) and np.all(y[:,0]<100)
 body=q[0]['core']&q[1]['core']
 g=(distance>=7)
 color=color_sections(pts,im,dict(all=np.ones(n,bool),within=v,excluded=~v,both_core=v&body,
        inner=v&g,outer=v&~g,depth_pass=v&dp,depth_fail=v&~dp))
 for label,j in [('Z',2),('Omni',3)]:
    assert abs(color['all'][label]['residual']-t['residual'][j])<1.e-6
 pat=scope(x,y,im,a)
 base=compare(pat,np.ones(len(x),bool),full=True,mix=True)
 for l,j in [('real',0),('Z',2),('Omni',3)]:
    got=base['cross'][l]['px'];want=t['px'][j]
    assert (got is None and want is None) or (got is not None and want is not None and abs(got-want)<1e-7)
 texture={l:[gray_stats(k[l]) for k in pat] for l in labels}
 # Shift score on disjoint halves uses the same primary matched pixels.
 halves={}
 for j,dim in enumerate(('x','y')):
    ids=np.argsort(x[:,j],kind='stable')
    half=np.zeros(len(x),bool);half[ids[:len(x)//2]]=True
    halves[dim]=[compare(pat,subset) for subset in [half,~half]]
 robust={name:compare(pat,sub[v]) for name,sub in [('interior7',g),('core',body),('identity',own),('depth',dp),('outer',~g)]}
 border=wa.valid(x)&wa.valid(y)
 robust['radius8_shared']=compare(pat,border)
 robust['radius16_shared']=compare(scope(x,y,im,wa),border,wa)
 # Stability under independent deletion of spatial blocks, keeping the original score intact.
 divs=(np.floor((x+.5)/16)).astype(int)
 tile_key=np.unique(divs,axis=0,return_inverse=True)[1].reshape(-1)
 folds=[]
 for j in np.unique(tile_key):
    subset=tile_key!=j
    if subset.sum()>=30:folds.append(compare(pat,subset))
 def sensitivity(l):
    valid=[u['cross'][l] for u in folds if u['cross'][l]['ok']]
    return dict(ok=len(valid),n=len(folds),px_q10_50_90=np.quantile([g['px'] for g in valid],[.1,.5,.9]).tolist() if valid else None)
 loo={l:sensitivity(l) for l in labels}
 predicted={};cross_leak={}
 for l in labels:
    pair=base['cross'][l]
    cross_leak[l]=[]
    for direction,delta,xy,mask in [('f',pair['f'],y,masks[1]),('r',pair['r'],x,masks[0])]:
        inside=samplemask(mask,xy+delta['xy'])
        cross_leak[l].append(dict(ok=delta['ok'],outside=int((~inside).sum()),fraction=simple(~inside)))
    if l=='real':continue
    fy,sy=base['same'][l];raw=base['cross']['real']
    if all(u['ok'] for u in [fy,sy,raw,pair]):
        fwd=np.array(fy['xy']);side=np.array(sy['xy'])
        guess=np.array(raw['xy'])+side-fwd
        predicted[l]=dict(expected=guess.tolist(),actual=pair['xy'],error=norm(np.array(pair['xy'])-guess),
            common_component=((fwd+side)/2).tolist(),relative_component=(side-fwd).tolist())
 rows=dict(name=t['name'],raw=t['raw'],actor=t['actor'],pair=t['pair'],boxes=boxes,metrics=base,
        color=color,texture=texture,visibility=vis,shifted_mask=cross_leak,predicted=predicted,
        subsets=robust,halves=halves,leave_one_tile_out=loo,
        dense=[dense(cam,mask) for cam,mask in zip(im,masks)])
 return rows
def run(stage):
 folder,cert,src,target=data(stage)
 rows=[analyze(folder,cert,t) for t in target]
 out=dict(source=sha(__file__),stage=stage,checkpoint=cert['checkpoint'],metrics=sha(src),manifest=sha(folder/'manifest.json'),
    calibration=cert['calibration_checkpoint'],omni=sha(OM/'complete.json'),ray_index=sha(r.O/'ref/index.json'),
    gt=sha(r.G/'rgb/manifest.json'),alignment=sha(a.__file__),fixed_order=['CAM_FRONT','CAM_FRONT_RIGHT'],
    rows=rows,notes=[
    'Real, corrected Z and original OmniRe. Numeric row order is front then front-right. RGB targets and LiDAR are unchanged. OmniRe fitted all times including these 10 held-out S1 instances.',
    'The primary metric is the mean bidirectional length in 832x480 pixels, not the norm of the averaged signed shift vector. Failing bidirectional estimates have null px. f is front-to-right and r is right-to-front. A positive dx samples the second image farther right. xy=(f-r)/2. Closure is norm(f+r). For same-camera matching the real image is first.',
    'The 8px search uses original acceptance tests on at least 30 rays. Higher-radius results use a shared 19px frame inset. near_best counts locations within 0.015 of maximum. Disconnected components or second local maxima diagnose multiple peaks; a low margin alone can indicate a single broad ridge.',
    'Interior7 requires both points >=7 coarse pixels from the projected actor ID / real vehicle semantics boundary. Core is the archived common eroded vehicle class. Identity uses Z owner>=0.5 both sides. Depth uses both models and cameras alpha>=.5 and optical error <=.15+.025Z. These are conditional diagnostics only.',
    'Reported leakage is the fraction of sampled locations outside the reference object support after the shift. The target mask is a projection proxy, not a precise instance outline. Halves split by rank of front x or y. Leave-one-tile-out blocks are 16 canvas pixels square. Dense same-camera check uses up to 2200 sampled points on the full visible object mask per camera.',
    'Predicted signed cross-view offset assumes same-camera translations add to the measured physical displacement. The difference from the observed offset is descriptive, not a pose estimate.',
    'All color rows use 0-255 bilinear RGB differences on the production canvas. All uses the full paired LiDAR sample. Within is the registration inset. Residual subtracts the signed real camera difference per beam and channel before absolute value.'])
 dst=HERE/f'images_{stage}.json';save(dst,out)
 print('PASS',stage,len(rows),dst.stat().st_size,sha(dst),flush=True)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser()
 p.add_argument('stage',type=int,choices=z.FORMAL)
 run(p.parse_args().stage)
