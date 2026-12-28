"""Scene-065 coordinate-only training log audit. No model reads."""
from training_support import *
raw,v,groups,why=obtain()
trace=None
logs={}
def statgroups(rows):
 def numeric(seq):
  out={}
  for k in ('median_depth','surface_mass','surface_loss','surface_free_mass','road_added_l1','road_depth','road_surface_support','road_front_occupancy','road_normal_loss','static_depth_loss'):
   arr=[s[k] for s in seq if k in s and (s.get('median_target',1) or k in ('road_normal_loss','static_depth_loss'))]
   if arr:out[k]=round(float(np.mean(arr)),7)
  out['samples']=len(seq);out['median_n']=sum(s.get('median_target',0) for s in seq)
  out['alpha_ge50']=sum(s.get('surface_ge50',0) for s in seq)/max(1,out['median_n'])
  out['valid']=sum(s.get('median_valid',0) for s in seq)/max(1,out['median_n'])
  return out
 return dict(all=numeric([x['stats'] for x in rows]),right_close=numeric([x['stats'] for x in rows if 65<=x['raw']<=73 and x['camera_name']=='CAM_FRONT_RIGHT']),front_close=numeric([x['stats'] for x in rows if 65<=x['raw']<=73 and x['camera_name']=='CAM_FRONT']))
for m,(r,j,f) in roots.items():
 def lines(k):return [json.loads(l) for n in ['formal_R','formal_SH'] for l in open(j/n/(k+'.jsonl'))]
 ss=lines('steps');sg=lines('sgcm')
 seq=[(x['step'],x['raw'],x['camera_name'],x['pose_timestamp'],x['time_shift']) for x in ss]
 if trace is None:trace=seq
 assert trace==seq
 init=ss[0]['static_points']
 totals={}
 for a,b in [(0,5000),(0,2000),(2000,3000),(3000,4000),(4000,5000),(4500,5000)]:
  vv=[p for p in sg if a<p['step']<=b]
  sums={k:sum(p[k] for p in vv) for k in ('pruned','cloned','split_parents','geometric_candidate_clone','excluded_cloned_lineage')}
  delta=sum(p['points_after']-p['points_before'] for p in vv)
  assert delta==sums['cloned']+sums['split_parents']-sums['pruned']
  n=ss[b-1]['static_points'];start=ss[a-1]['static_points'] if a else init
  totals[str((a,b))]=dict(net_sgcm=delta,net_other=n-start-delta,points=n,**sums,training=statgroups(ss[a:b]))
 logs[m]=dict(start=init,totals=totals,sources={str(j/n/(k+'.jsonl')):sha(j/n/(k+'.jsonl')) for n in ('formal_R','formal_SH') for k in ('steps','sgcm')})
 print(m,init,totals['(0, 5000)']);print('last 500',totals['(4500, 5000)']['training'])
meta=json.loads(next(s for s in open(roots['Z05'][1]/'formal_SH.log') if s.startswith('SGCM_INIT '))[10:])
assert meta['plane_model']==read(J/'coord/scene/plane.json')['plane_model']
assert np.array_equal(np.array(meta['world_to_model']),T)
out=dict(source=sha(__file__),same_camera_pose_shift_draws=len(trace),plane_model_exact=True,T_exact=True,fit=meta['ground_fit'],measurements=logs)
(A/'training_logs.json').write_text(json.dumps(out,indent=1,allow_nan=False))

