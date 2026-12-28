"""Project fixed held beam locations and their rendered expected-depth proxies into real train targets."""
from training_support import *
raw,v,groups,why=obtain()
rad=read(B.parent/'s1_visibility_loss_20261225/records/rays.json')
sel=groups['lost']
def measure(m,r,j,e):
 v0={(a['raw'],a['camera']):a for a in read(read(r/'config_C.json')['front3_views'])}
 t=Path(next(s.split("'")[1] for s in (r/'code/median_depth.py').read_text().splitlines() if s.startswith('ROOT=')))/'records/targets.json'
 med=read(t)
 cam=ds.CAM[3]
 poses=[];errs=[];errs_pair=[];zero=[];gtmid=[]
 for side,h in [(1,0),(3,3)]:
  c=ds.CAM[side]
  x,y,z=v[sel,h:h+3].T
  with np.load(e/'depth'/f'069_{c}.npz') as f:
   zz=f['static_z'][y.astype(int),x.astype(int)]
   pa=f['static_alpha'][y.astype(int),x.astype(int)]
  pos=xyz(v0[69,c],x+.5,y+.5,z,2);pred=xyz(v0[69,c],x+.5,y+.5,zz,2)
  gtmid.append(pos)
  poses.append((pos,pred,pa))
  errs.append(np.stack([zz-z,pred[:,2]-pos[:,2]],1))
 def split(vals):
  return dict(n=len(vals),bias_m=float(np.mean(vals[:,0])),mae_m=float(np.abs(vals[:,0]).mean()),pass_rate=float(np.mean(abs(vals[:,0])<=.15+.025*vals[:,1])),p95_abs=float(np.quantile(abs(vals[:,0]),.95)))
 table={};counts={};seen={}
 mid=np.mean(gtmid,axis=0)
 for key,val in [('F',poses[0]),('R',poses[1])]:
  pos,pred,al=val;valid=np.minimum(poses[0][2],poses[1][2])>=.5
  table[key]=dict(depth=stat(errs[0 if key=='F' else 1][valid,0]),height_shift=stat(errs[0 if key=='F' else 1][valid,1]))
  for suffix,pp in [('gt',pos),('expected',pred)]:
   counts[key+'_'+suffix]=[]
   seen[key+'_'+suffix]=[]
 for i in range(199):
  if i%5==4:continue
  file=f'{i:03}_{cam}.npy'
  cp=v0[i,cam]
  p=np.array(cp['T_source_world_from_camera']);K=np.array(cp['K'])
  a=np.load(Path(med['folder'])/file);pix,z=a.T
  zmap=np.zeros(480*320);zmap[pix.astype(int)]=z
  real=np.load(Path(rad['folder'])/file);real=real[real[:,1]==2]
  measurements=zmap[real[:,0].astype(int)]
  mask=(measurements>0)
  ids=real[mask,0].astype(int);zs=real[mask,2];diff=measurements[mask]-zs
  if len(ids):
   q=xyz(cp,ids%480+.5,ids//480+.5,zs)
   nearby=cKDTree(mid).query(q)[0]<.5
   errs_pair.extend(np.column_stack([diff[nearby],zs[nearby],np.full(nearby.sum(),i)]))
  for key,(pos,pred,al) in [('F',poses[0]),('R',poses[1])]:
   for suffix,q in [('gt',pos),('expected',pred)]:
    cc=(q-p[:3,3])@p[:3,:3];uv=cc@K.T
    x,y=np.floor(uv[:,:2]/np.maximum(.1,cc[:,2,None])).T.astype(int)
    use=(cc[:,2]>1)&(x>=0)&(x<480)&(y>=0)&(y<320)&valid
    idx=np.where(use)[0];md=zmap[y[use]*480+x[use]]
    key2=key+'_'+suffix;yes=md>0
    dz=cc[idx,2]-md
    counts[key2].append(np.column_stack([dz[yes],md[yes],np.full(yes.sum(),i),idx[yes]]))
 for key,a in counts.items():
  p=np.concatenate(a)
  def summary(a):
   if not len(a):return None
   free=a[:,0]<-(.15+.025*a[:,1]);occl=a[:,0]>.15+.025*a[:,1]
   return dict(**split(a),free=int(free.sum()),behind=int(occl.sum()),rays_with_free=int(len(set(a[free,3]))),rays=int(len(set(a[:,3]))),steps=int(len(set(a[:,2]))))
  counts[key]=dict(all=summary(p),local=summary(p[(p[:,2]>=65)&(p[:,2]<=73)]))
 x=np.array(errs_pair);near=x[(x[:,2]>=65)&(x[:,2]<=73)]
 return dict(held_expected_error=table,projected_to_right_D=counts,right_training_direct_local_area=split(x),right_training_direct_local_area_raw65to73=split(near))
out=dict(script=sha(__file__),training_support=sha(A/'training_support.py'),scope='Raw069 165 formerly successful beams. 161 jointly covered in Z. Expected depth is an alpha-weighted proxy, no assertion that a Gaussian exists at that exact 3D location. Comparisons at each training pixel, non-independent, no optimization.',
         rows={m:measure(m,*source) for m,source in roots.items()})
(A/'reproject.json').write_text(json.dumps(out,indent=1,allow_nan=False))
for m,d in out['rows'].items():
 print(m,d['held_expected_error'])
 print(d['right_training_direct_local_area'],d['right_training_direct_local_area_raw65to73'])
 print('R_gt',d['projected_to_right_D']['R_gt'])
 print('R_pred',d['projected_to_right_D']['R_expected'])

