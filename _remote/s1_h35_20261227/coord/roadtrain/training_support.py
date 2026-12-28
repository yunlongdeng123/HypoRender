"""Training-side support of the 890 fixed both-camera rays. CPU only."""
import os,sys,json,hashlib,collections
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
import numpy as np
from scipy.spatial import cKDTree
A=Path(__file__).resolve().parent
B=A.parents[1];W=Path('/root/autodl-tmp/_wsjob');J=W/B.name
S=B.parent/'s1_d_hires_20261227'
sys.path.insert(0,str(S))
import depth_score as ds
read=ds.data;sha=ds.digest
old=W/'s1_surface_20261226/D/runtime'
new=J/'coord/D/runtime'
roots={'D05':(old,old.parent/'job',J/'init_eval/D05'),'Z05':(new,J/'coord/trials/z1/job',J/'coord/eval/Z05')}
T=np.loadtxt(new/'inputs/transform_matrix.txt')
scale=np.linalg.norm(T[:3,2])
def obtain():
 g=ds.grids(ds.load_meta());res=[];flags=[]
 for i in ds.FOUR:
  f,r=(g[i,k]['native'] for k in (1,3))
  beams,a,b=np.intersect1d(f['beam'],r['beam'],return_indices=True)
  good=[];miss=[]
  for m,(root,job,fields) in roots.items():
   ok=[];why=[]
   for grid,h,k in ((f,a,1),(r,b,3)):
    p=fields/'depth'/f'{i:03}_{ds.CAM[k]}.npz'
    v=np.load(p);x,y,z=[grid[key][h] for key in ('x','y','z')];al=v['static_alpha'][y,x];d=v['static_z'][y,x]-z
    ok.append((al>=.5)&(np.abs(d)<=.15+.025*z))
    why.append(np.where(al<.5,0,np.where(d<-(.15+.025*z),1,np.where(d>.15+.025*z,2,3))))
   good.append(ok[0]&ok[1]);miss.append(np.array(why).T)
  flags.append(np.column_stack([np.full(len(a),i),*good,*miss]))
  res.append(np.c_[f['x'][a],f['y'][a],f['z'][a],r['x'][b],r['y'][b],r['z'][b]])
 f=np.concatenate(flags);v=np.concatenate(res)
 raw=f[:,0];d=f[:,1]>0;z=f[:,2]>0;lost=d&~z
 assert (d.sum(),z.sum(),lost.sum())==(702,542,165) and np.all(raw[lost]==69)
 groups=dict(lost=lost,kept69=(raw==69)&d&z,bad69=(raw==69)&~d&~z,others=raw!=69)
 return raw,v,groups,{k:dict(collections.Counter(str(tuple(map(int,row))) for row in f[sel,5:7])) for k,sel in groups.items()}
def stat(x):
 x=np.asarray(x,dtype=float)
 return dict(mean=float(x.mean()),median=float(np.median(x)),p90=float(np.percentile(x,90)),p10=float(np.percentile(x,10)))
def xyz(c,x,y,z,scale=1.):
 p=np.asarray(c['T_source_world_from_camera']);u=np.c_[x/scale,y/scale,np.ones_like(x)]
 return (u@np.linalg.inv(c['K']).T*z[:,None])@p[:3,:3].T+p[:3,3]
def survey(m,root,job,fields,raw,v,groups):
 cfg=read(root/'config_C.json');views={(u['raw'],u['camera']):u for u in read(cfg['front3_views'])}
 meta=read(root/'evidence/road_initialization_latest.json' if m=='D05' else job/'formal_SH/road_initialization_latest.json')
 pts=[];dist=[]
 for i in ds.FOUR:
  part=v[raw==i]
  p,q=[xyz(views[i,ds.CAM[k]],part[:,h]+.5,part[:,h+1]+.5,part[:,h+2],2) for k,h in [(1,0),(3,3)]]
  pts.append(((p+q)*.5@T[:3,:3].T+T[:3,3])/scale)
  dist.append(np.linalg.norm(p-q,axis=1))
 query=np.concatenate(pts);mask=np.load(cfg['capture_box_mask']);mu=mask['xyz_model'].astype('d')/scale;rem=mask['remove'];n=meta['original_static_kept']
 road=np.load(root/'cache/road_map.npz');cells=road['xyz'].astype('d')/scale
 assert np.allclose(mu[n:],cells[meta['road_ids']],atol=1.e-4)
 plane=road['plane'];sg=query@plane[:3]+plane[3]/scale
 vals=dict(depth_m=v[:,2],pair_approx_error_m=np.concatenate(dist),signed_plane_m=sg,plane_near=abs(sg)<.25)
 ords=mu[:n][~rem[:n]];tree=cKDTree(mu)
 dist,idx=tree.query(query,k=8)
 for label,a in [('ordinary',ords),('road',mu[n:]),('cells',cells),('all',mu[~rem])]:
  t=cKDTree(a);d,u=t.query(query,k=4)
  vals[label+'_1_m']=d[:,0];vals[label+'_4_m']=d[:,3]
  vals[label+'_within25cm']=t.query_ball_point(query,.25,return_length=True)
  if label=='ordinary':
   q=a[u.ravel()]
   nearest=tree.query(q,k=4)[0][:,1:]
   vals['ord_knn_scale_m']=np.maximum(np.sqrt((nearest**2).mean(1)),np.sqrt(1e-7)/scale).reshape(len(query),-1).mean(1)
   nr=(q.reshape(len(query),4,3)-query[:,None])
   vals['ord_4_height_m']=(nr@plane[:3]).mean(1)
   vals['ord_4_std_m']=(nr@plane[:3]).std(1)
   vals['ord_4_horiz_m']=np.linalg.norm(nr-(nr@plane[:3])[:,:,None]*plane[None,None,:3],axis=2).mean(1)
 t=Path(next(s.split("'")[1] for s in (root/'code/median_depth.py').read_text().splitlines() if s.startswith('ROOT=')))/'records/targets.json'
 med=read(t)
 fvis=[];fhid=[];right=[];frames=[];reproj=[]
 for i in range(199):
  if i%5==4:continue
  a=np.load(root/f'cache/road_target_{i:03d}.npz')
  ids=a['ids'];visible=a['visible'];p=cells[ids]
  fvis.append(p[visible]);fhid.append(p[~visible]);frames.append([i,len(p),int(visible.sum())])
  c=np.load(root/f'cache/camera_{i:03d}.npz')
  w=c['w2c'];cc=p@w[:3,:3].T+w[:3,3]/scale;uv=cc@c['k'].T;uv=uv[:,:2]/uv[:,2:]
  reproj.append(abs(uv-a['xy']).max(1))
  name=f'{i:03d}_CAM_FRONT_RIGHT.npy'
  rays=np.load(Path(med['folder'])/name)
  if len(rays):
   pix,z=rays.T
   q=xyz(views[i,ds.CAM[3]],pix%480,pix//480,z)
   right.append((q@T[:3,:3].T+T[:3,3])/scale)
 for label,part in [('front_visible',fvis),('front_hidden',fhid),('right_d',right)]:
  t=cKDTree(np.concatenate(part))
  vals[label+'_within25cm']=t.query_ball_point(query,.25,return_length=True)
  vals[label+'_within50cm']=t.query_ball_point(query,.5,return_length=True)
  vals[label+'_1_m']=t.query(query)[0]
 frames=np.asarray(frames);rp=np.concatenate(reproj)
 return dict(seed=[n,int((~rem[:n]).sum()),len(mu)-n],plane=plane.tolist(),cells=len(cells),targets=frames[:,1:].sum(0).tolist(),reprojection_px_max=float(rp.max()),right=sum(map(len,right)),groups={k:{name:stat(ar[sel]) for name,ar in vals.items()} for k,sel in groups.items()})
if __name__=='__main__':
 raw,v,groups,why=obtain()
 res={m:survey(m,*source,raw,v,groups) for m,source in roots.items()}
 out=dict(source=sha(__file__),grid=sha(S/'depth_score.py'),groups={k:int(a.sum()) for k,a in groups.items()},failure_codes='front,right: 0 opacity,1 near,2 far,3 ok',failures=why,results=res,
 limits='Proximity to fixed held-out rays in training data. Both-camera backprojection midpoint approximates the return, affected by pixel quantization. D filtering and exact opacity are not inferred from initial seed proximity. No held-out points supplied to training.')
 (A/'training_support.json').write_text(json.dumps(out,indent=1,allow_nan=False))
 print(why)
 for m in res:
  v=res[m];print(m,{k:x for k,x in v.items() if k!='groups'})
  print({k:round(y['mean'],5) for k,y in v['groups']['lost'].items()})

