#!/root/autodl-tmp/envs/drivingeditor/bin/python -IB
"""CPU-only pose audit. Default prints an audit digest. --write publishes the single immutable JSON result."""
import os,sys,hashlib,shutil,gzip,struct
from pathlib import Path
assert __debug__ and os.environ.get('CUDA_VISIBLE_DEVICES')==''
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
if os.nice(0)<19:os.nice(19-os.nice(0))
sys.dont_write_bytecode=True
src=Path(__file__).resolve()
out=src.with_suffix('.json')
assert src==Path('/root/HypoRender/_remote/s1_robust_20261230/omni_pose.py')
assert sys.argv[1:] in ([],['--write'])
def digest(data):return hashlib.sha256(data).hexdigest()
def filehash(p):return digest(p.read_bytes())
assert shutil.disk_usage('/').free>10**10
from collections import OrderedDict
import zipfile,pickle,io,os,json
j=Path('/root/autodl-tmp/_wsjob');ck=j/'s1_registration_20261227/omni/cache/full_040000.pt'
assert ck.resolve().name=='a2b4bb7b169c342ae398e933254573a844e1ac16e195b5897738757e32226911.pt'
class Token:
 def __init__(self,*a,**k):self.args=a
 def __setstate__(self,s):pass
class Meta(pickle.Unpickler):
 def find_class(self,m,n):
  if (m,n)==('collections','OrderedDict'):return OrderedDict
  return Token
 def persistent_load(self,pid):return Token(pid)
with zipfile.ZipFile(ck) as z:
 p,=[p for p in z.namelist() if p.endswith('/data.pkl')]
 assert z.getinfo(p).file_size<1_000_000
 meta=z.read(p)
 d=Meta(io.BytesIO(meta)).load()
om_hash={'data.pkl':digest(meta)}
cfg=d['config']
import numpy as np
models=d['model']['models']
def array(group,k,dt='<f4'):
 v=models[group][k];sid=v.args[0].args[0][2];offset=v.args[1];shape=v.args[2]
 with zipfile.ZipFile(ck) as z:
  name=p.split('/')[0]+'/data/'+str(sid);size=z.getinfo(name).file_size
  assert size<5_000_000
  assert offset==0 and np.prod(shape)*np.dtype(dt).itemsize==size,(group,k,shape,size)
  buf=z.read(name)
  om_hash[group+'#'+k]=digest(buf)
  return np.frombuffer(buf,dtype=dt).reshape(shape)
def rot(v):
 a1=v[:,:3];a2=v[:,3:]
 a1=a1/np.linalg.norm(a1,axis=-1,keepdims=True)
 a2=a2-(a1*a2).sum(axis=-1,keepdims=True)*a1
 a2/=np.linalg.norm(a2,axis=-1,keepdims=True)
 return np.stack((a1,a2,np.cross(a1,a2)),axis=1)
sc=j/'OmniRe_scene065_pre_gpu_20261208/data/processed/validation/065'
objs=json.loads((sc/'instances/instances_info.json').read_bytes())

from scipy.spatial.transform import Rotation
i=j/'s1_identity_20261230'
assert shutil.disk_usage(i).free>10**10
assert d['schema']=='OmniRe.full_state.v1' and d['next_step']==40001 and d['model']['step']==40000
assert cfg['trainer']['optim']['num_iters']==40000 and cfg['data']['pixel_source']['test_image_stride']==0
assert cfg['model']['Affine']['params']['pixel_affine'] is False
def read(p):return json.loads(p.read_bytes())
def norm(x):return np.linalg.norm(x,axis=-1)
def num(x):return round(float(x),8)
def stats(x):
 a=np.asarray(x,dtype=float)
 if not len(a):return None
 assert np.isfinite(a).all()
 return dict(n=len(a),mean=num(a.mean()),p50=num(np.median(a)),p95=num(np.quantile(a,.95)),maximum=num(a.max()))
def angle(q):
 return np.degrees(Rotation.from_quat(q[:,[1,2,3,0]]).magnitude())
def i10():
 # Read only the small trajectory bank from the gzip legacy state. Torch code and model classes are never imported.
 st={}
 class Legacy(Meta):
  def find_class(self,m,n):
   if m=='torch' and n.endswith('Storage'):return n
   return super().find_class(m,n)
  def persistent_load(self,pid):
   assert pid[0]=='storage' and pid[5] is None
   st[pid[2]]=pid[1],pid[4]
   return Token(pid[2])
 path=i/'fit1/10000/complete_010000.pt'
 marker=read(path.with_suffix('.pt.json'))
 assert marker['bytes']==path.stat().st_size and marker['sha256']==read(i/'fit1/F10.json')['checkpoint']
 values={};hashes={}
 with gzip.open(path,'rb') as f:
  for _ in range(3):Legacy(f).load()
  state=Legacy(f).load();order=Legacy(f).load()
  assert state['step']==10000 and state['schema']=='scratch_layers.complete.v1'
  names=('residual','available','base_positions','base_quaternions')
  slots={v.args[0].args[0]:(k,v.args[2]) for k,v in state['bank'].items() if k in names}
  for idx in order:
   dt,count=st[idx];dtype=np.dtype({'FloatStorage':'<f4','LongStorage':'<i8','ByteStorage':'B','BoolStorage':'?'}[dt])
   assert struct.unpack('<q',f.read(8))[0]==count
   if idx in slots:
    name,shape=slots[idx]
    assert count==np.prod(shape) and count<30000
    buf=f.read(count*dtype.itemsize)
    values[name]=np.frombuffer(buf,dtype).reshape(shape)
    hashes[name]=digest(buf)
    if len(values)==len(slots):break
   else:f.seek(count*dtype.itemsize,1)
 assert set(values)==set(names)
 return values,dict(receipt_sha256=marker['sha256'],selected_bytes_sha256=hashes)
frames_path=j/'s1_multiview_a9_20261204/data/frames.json'
frames=read(frames_path)
assert [r['raw'] for r in frames]==list(range(199))
times=np.array([f['timestamp_us'] for f in frames],dtype=np.int64)
seconds=(times-times[0])*1e-6
assert np.min(np.diff(seconds))>.095 and np.max(np.diff(seconds))<.105
folder=sc/'instances'
ego=np.loadtxt(sc/'ego_pose/000.txt')
assert np.allclose(frames[0]['T_world_from_ego'],ego,rtol=0,atol=1.e-10)
inv=np.linalg.inv(ego)
roster_path=i/'runtime/evidence/actor_roster.json'
names={v:int(k)-1 for k,v in read(roster_path).items()}
truth={}
for raw,f in enumerate(frames):
 E=np.array(f['T_world_from_ego'])
 for v in f['objects']:
  if v['type']!=1:continue
  label=names[v['track_id']]
  transform=np.eye(4)
  transform[:3,3]=v['center_vehicle']
  transform[:3,:3]=Rotation.from_euler('z',v['heading_vehicle']).as_matrix()
  assert (label,raw) not in truth
  truth[label,raw]=(E@transform,np.array(v['dimensions']))
def body(a,r):
 return truth[a,r][0][:3,:3]
def velocity(a,r,width=1):
 if not all((a,k) in truth for k in range(r-width,r+width+1)):return np.full(3,np.nan)
 return (truth[a,r+width][0][:3,3]-truth[a,r-width][0][:3,3])/(seconds[r+width]-seconds[r-width])
def local(a,r,d):
 return body(a,r).T@d
def parse_omni():
 ids=array('RigidNodes','points_ids','<i8').reshape(-1)
 fv=array('RigidNodes','instances_fv','?')
 pos=array('RigidNodes','instances_trans').astype(float)
 rotq=array('RigidNodes','instances_quats').astype(float)
 assert pos.shape==(199,16,3) and fv.shape==(199,16)
 deltas={};counts={};errors=[];rot_err=[];box_err=[]
 for item in d['roster']['RigidNodes']:
  k=item['model_instance'];ob=objs[str(item['true_instance'])]
  a=names[ob['id']];s=ob['frame_annotations']
  assert ob['class_name']=='Vehicle' and a not in counts
  counts[a]=int((ids==k).sum())
  assert np.array_equal(s['frame_idx'],np.flatnonzero(fv[:,k]))
  for r,o,sz in zip(s['frame_idx'],s['obj_to_world'],s['box_size']):
   source=np.array(o).reshape(4,4);M,size=truth[a,r]
   errors.append(norm(M[:3,3]-source[:3,3]))
   rot_err.append(np.abs(source[:3,:3]-M[:3,:3]).max())
   box_err.append(np.abs(size-sz).max())
   # RigidNodes uses object-to-world rotation, scalar-first quaternion and camera-independent world translations.
   R=Rotation.from_quat(rotq[r,k,[1,2,3,0]]).as_matrix()
   model=ego[:3,:3]@R
   ang=np.degrees(Rotation.from_matrix(model@M[:3,:3].T).magnitude())
   delta=ego[:3,:3]@pos[r,k]+ego[:3,3]-M[:3,3]
   np.testing.assert_allclose(delta,ego[:3,:3]@(pos[r,k]-(inv@source)[:3,3]),atol=1.e-9,rtol=0)
   deltas[a,r]=(delta,ang)
 assert len(deltas)==2287 and max(errors)<1.e-8 and max(rot_err)<1.e-8 and max(box_err)<1.e-8
 assert max(z[1] for z in deltas.values())<5.0
 return deltas,counts,dict(n=len(deltas),max_center_error_m=num(max(errors)),max_rotation_matrix_error=float(max(rot_err)),
    max_dimensions_error_m=num(max(box_err)),reference='ego_pose/000.txt and frame T_world_from_ego times local yaw and box center')
def parse_i10():
 bank,ref=i10()
 cfg_i=read(i/'runtime/config_C.json')
 T=np.loadtxt(i/'runtime/inputs/transform_matrix.txt')
 scale=norm(T[:3,0]);B=T[:3,:3]/scale
 np.testing.assert_allclose(B.T@B,np.eye(3),rtol=0,atol=1.e-7)
 dz=read(i/'runtime/inputs/s1_dz.json')['dz_m']
 aa=[k-1 for k in cfg_i['dynamic_actor_ids']]
 counts={int(k)-1:v for k,v in read(i/'fit1/F10.json')['actors'].items()}
 z=np.tanh(bank['residual'].astype(float))
 translations=z[...,:3]*cfg_i['editable_pose_translation_bound_m']@B
 angles=np.degrees(2*np.arctan(norm(z[...,3:])*np.radians(cfg_i['editable_pose_rotation_bound_deg'])/2))
 deltas={};errs=[];re=[]
 for raw,k in np.argwhere(bank['available']):
  a=aa[k];r=int(raw)
  M=truth[a,r][0]
  base=B.T@((bank['base_positions'][r,k]-T[:3,3])/scale)-np.array([0,0,dz[r]])
  errs.append(norm(base-M[:3,3]))
  R=Rotation.from_quat(bank['base_quaternions'][r,k,[1,2,3,0]]).as_matrix()
  re.append(np.abs(B.T@R-M[:3,:3]).max())
  deltas[a,r]=(translations[r,k],angles[r,k])
 assert len(deltas)==2351 and max(errs)<1.e-4 and max(re)<1.e-5
 return deltas,counts,dict(ref,n=len(deltas),max_center_error_m=num(max(errs)),max_matrix_error=num(max(re)),
              world_to_model_scale=float(scale),max_tanh_fraction=num(np.abs(z[bank['available']]).max()))
def camera_fit():
 x=array('CamPose','embeds.weight').astype(float)
 rotation=rot(x[:,3:]+np.array([1.,0,0,0,1.,0]))
 rad=Rotation.from_matrix(rotation).magnitude()
 affine={k:array('Affine',k) for k in models['Affine']}
 assert all(not np.count_nonzero(v) for k,v in affine.items() if k!='decoder.2.bias')
 shared=affine['decoder.2.bias'].reshape(3,4).astype(float)+np.eye(3,4)
 return dict(training_camera_translation_m=stats(norm(x[:,:3])),training_camera_rotation_deg=stats(np.degrees(rad)),
             affine_shared_3x4=shared.round(8).tolist(),nonzero_affine_tensors=['decoder.2.bias'],
             export='novel_view disables camera pose optimization. Learned shared RGB transform still applied.')
def group_center(y,g):
 ret=y.copy()
 for key in np.unique(g):
  keep=g==key
  ret[keep]-=y[keep].mean(0)
 return ret
def residual(e):
 return dict(distance_m=stats(norm(e)),rms_m=num(np.sqrt(np.mean(norm(e)**2))))
def slope(x,y):
 scale=(x*x).sum()
 return float((x*y).sum()/scale) if scale>1.e-10 else None
def time_fit(x,y,g):
 # All rows are in the instantaneous annotation's local, metric axes.
 # Frisch-Waugh-Lovell removes the actor intercept from both regressors.
 if not len(g):return None
 xc=group_center(x,g);yc=group_center(y,g)
 t=slope(xc,yc);raw=slope(x,y)
 ans=dict(n=len(g),actors=len(np.unique(g)),speed_mps=stats(norm(x)),velocity_after_centering_mps=stats(norm(xc)),
       before=residual(y),fixed_body_bias=residual(yc),raw_fit_ms=None if raw is None else num(raw*1000),
       raw_plus50=residual(y-.050*x),bias_plus50=residual(yc-.050*xc),bias_minus50=residual(yc+.050*xc),
       joint_fit_ms=None if t is None else num(t*1000))
 if t is not None:
  ans['bias_fitted_time']=residual(yc-t*xc)
  denom=(yc*yc).sum()
  if denom>1e-10:
   ans['within_sse_fraction_removed_at_50ms']=num(1-((yc-.05*xc)**2).sum()/denom)
   ans['within_sse_fraction_removed_by_fitted_time']=num(1-((yc-t*xc)**2).sum()/denom)
  if len(np.unique(g))>=3:
   loo=[slope(xc[g!=a],yc[g!=a]) for a in np.unique(g)]
   if all(v is not None for v in loo):ans['leave_one_actor_out_ms_range']=[num(min(loo)*1000),num(max(loo)*1000)]
 return ans
def analyse(recs,keys,per_actor=True):
 order=sorted(keys);groups=np.array([k[0] for k in order])
 y=np.array([local(*k,recs[k][0]) for k in order])
 angle_deg=np.array([recs[k][1] for k in order])
 yc=group_center(y,groups)
 full=dict(raw=residual(y),fixed_body_bias=residual(yc),angle_deg=stats(angle_deg),actors=len(np.unique(groups)))
 result=dict(all=full)
 for h in (1,2):
  speed=np.array([local(*k,velocity(*k,h)) for k in order])
  use=np.isfinite(speed).all(1)
  partitions={'all':use,'moving':use&(norm(speed)>=1),'slow':use&(norm(speed)<1)}
  result['central_'+str(h)]={label:time_fit(speed[q],y[q],groups[q]) for label,q in partitions.items()}
  if h==1 and per_actor:
   result['actors']={}
   for a in np.unique(groups):
    q=groups==a;v=q&use
    bias=y[q].mean(0)
    result['actors']['a'+str(a)]=dict(raw=residual(y[q]),angle_deg=stats(angle_deg[q]),body_bias_m=bias.round(7).tolist(),
       fixed_body_bias=residual(yc[q]),time=time_fit(speed[v],y[v],groups[v]))
   # Fit one time slope and one body intercept per actor on alternate contiguous seconds. Score only the opposite seconds.
   fold=np.array([(r//10)%2 for a,r in order])
   orig=[];base=[];fixed=[];fit=[];times=[]
   for f in (0,1):
    train=use&(fold==f);test=use&(fold!=f)
    xtr=group_center(speed[train],groups[train]);ytr=group_center(y[train],groups[train])
    t=slope(xtr,ytr);assert t is not None
    times.append(num(1000*t))
    for a in np.unique(groups[train]):
     qa=train&(groups==a);qt=test&(groups==a)
     if not qt.any():continue
     obs=y[qt]-y[qa].mean(0);dv=speed[qt]-speed[qa].mean(0)
     orig.extend(y[qt]);base.extend(obs);fixed.extend(obs-.05*dv);fit.extend(obs-t*dv)
   result['blocked_time_check']=dict(train_fit_ms=times,raw=residual(orig),fixed_body_bias=residual(base),
       bias_plus50=residual(fixed),bias_fitted_time=residual(fit))
 return result
def main():
 om,ompts,omchk=parse_omni()
 it,itpts,itchk=parse_i10()
 common=set(om)&set(it)
 assert len(set(ompts)&set(itpts))==14
 camera=camera_fit()
 inputs=[frames_path,roster_path,sc/'ego_pose/000.txt',folder/'instances_info.json',i/'runtime/config_C.json',
         i/'runtime/inputs/s1_dz.json',i/'runtime/inputs/transform_matrix.txt',i/'fit1/F10.json',
         j/'s1_vehicle_full_20261230/Omni40/manifest.json']
 ref=read(inputs[-1]);assert ref['checkpoint']+'.pt'==ck.resolve().name
 result=dict(schema='scene065.rigid_pose.v1',script_sha256=filehash(src),sources={str(v):filehash(v) for v in inputs},
   methods=[
    'Complete checkpoints measured on CPU. Only small selected tensor records were decoded. Full checkpoint SHA values refer to prior manifests. Entries include their own byte digests.',
    'World coordinates in meters. Omni pose mapped out of frame-0 ego, scalar-first local-to-world quaternion, exact annotation ID matching. I10 measures raw-knot residuals added to its tracked prior after removing normalization and frame shift. Rendering separately interpolates poses at camera exposure.',
    'All summary quantiles pool actor/frame rows with valid boxes. Statistics for shared use exactly the same 14 actor identities and timestamps. Physical presence does not imply visibility.',
    'Fixed body bias is the per-vehicle least-squares mean of annotation-rotation-transposed center residuals. This constant vector is removed, not a camera shift.',
    'Central h velocity is world center difference across consecutive labeled raw frames t-h to t+h divided by measured elapsed seconds. No endpoints, holes or fabricated velocities. Rotate into the local axes at t. Moving means at least 1 m/s, slow means below 1 m/s.',
    'Raw timing fit has no intercept. Joint fit regresses local residual on local velocity with one 3D intercept per vehicle and one shared scalar time lag per subset. Both velocity and offset are centered within each vehicle and subset. A positive lag means motion forward in time.',
    'Bias plus50 and minus50 refit the per-car intercept for that lag. SSE reductions are relative to bias alone. Blocked check splits alternating groups of ten raw times and fits each fold on the other. It checks repeatability of agreement on an already trained scene.',
    'Nearly constant local velocity is confounded with body offset. Timing agreement is descriptive. A moving-frame residual may also reflect coordinate gauge, viewpoint or optimizer drift.'
   ],
   omni=dict(checkpoint=ref['checkpoint'],selected_bytes_sha256=om_hash,alignment=omchk,counts={f'a{a}':k for a,k in ompts.items()},
       background=int(models['Background']['_means'].args[2][0]),deformable=int(models['DeformableNodes']['_means'].args[2][0]),
       deformable_class=objs[str(d['roster']['DeformableNodes'][0]['true_instance'])]['class_name'],
       camera=camera,trajectory=analyse(om,om)),
   i10=dict(alignment=itchk,counts={f'a{a}':k for a,k in itpts.items()},trajectory=analyse(it,it)),
   shared=dict(actors=['a'+str(a) for a in sorted(set(ompts)&set(itpts))],n=len(common),
     omni=analyse(om,common,False),i10=analyse(it,common,False)))
 buf=(json.dumps(result,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode()
 if '--write' in sys.argv:
  assert out.resolve()==out and not out.is_symlink()
  if not out.exists():
   with out.open('xb') as fh:
    fh.write(buf);fh.flush();os.fsync(fh.fileno())
  assert out.read_bytes()==buf
 print('POSE_CHECK',len(buf),digest(buf),len(common),flush=True)
 for name in ('omni','i10'):
  r=result[name]['trajectory']
  print(name,r['all'])
  for key,fit in r['central_1'].items():
   print(key,fit['n'],fit['joint_fit_ms'],fit.get('within_sse_fraction_removed_at_50ms'),fit.get('within_sse_fraction_removed_by_fitted_time'),
         [fit[z]['distance_m']['p50'] for z in ('before','fixed_body_bias','bias_plus50','bias_fitted_time')])
  print('blocked',r['blocked_time_check'])
if __name__=='__main__':main()
