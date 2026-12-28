"""Freeze an analysis-only decision record from the checked CPU-only data audits."""
from pathlib import Path
import json,hashlib
base=Path(__file__).resolve().parents[2]
def read(p):return json.loads((base/p).read_bytes())
def sha(p):return hashlib.sha256((base/p).read_bytes()).hexdigest()
files=['diagnosis/planning/train_front.json','diagnosis/planning/side/train_side.json','diagnosis/masks/diagnosis.json','diagnosis/masks/verify.json','diagnosis/masks/front.json','observed.json','paused.json']
front,side,prior,verification,rectified,ledger,pause=map(read,files)
assert set(side['training_raw'])==set(front['train'])==set(range(199))-set(range(4,199,5))
assert ledger['goal']==pause['complete']==25000 and ledger['stages']['Z25']['archive']['sha256']==pause['sha']
assert pause['last_logged']==pause['complete']+pause['partial'] and 0<pause['partial_cuda_s']<1200
a=side['combined']
assert a['guarded']==a['guarded_empty']+a['guarded_old_far']+a['guarded_old_same']+a['guarded_old_near']
cand={}
for k,z in side['cameras'].items():
    g=z['groups']['vehicle']
    assert z['meters_model_roundtrip_max_m']<1.e-4 and z['corrected_camera_invariance_max_m']<1.e-9
    assert g['guarded']==sum(v['guarded'] for t,v in z['groups'].items() if t!='vehicle')
    cand[k]={q:g[q] for q in ['views_guarded','guarded','guarded_empty','guarded_old_far','guarded_old_same','guarded_floor_same_pixel']}
    cand[k]['vehicles']={t:v['guarded'] for t,v in z['groups'].items() if t!='vehicle'}
assert sum(z['guarded'] for z in cand.values())==a['guarded']
frontq=front['groups']['all']
assert frontq['supported']>=frontq['negative']>=frontq['also_background_anchor']
for key in frontq:assert frontq[key]==sum(v[key] for k,v in front['groups'].items() if k!='all')
windows={}
for w,v in prior['windows'].items():
    if '_F_' not in w:continue
    windows[w]={k:v[k] for k in ['ref','ref_suppressed']}
    assert windows[w]['ref']>0
series=[dict(name=key,only=toggle,reference=ref) for key,toggle,ref in [
 ('A','no change, reproduce opaqueness and gradients on identical samples','Z05'),
 ('F1','exclude trusted front conflicts only from the negative dynamic opacity MSE, keep full image denominator','A'),
 ('F2','exclude the subset entering static geometry anchors only','A'),
 ('S1_mask','exclude side depth at trusted measured conflicts only','A'),
 ('S2_depth','populate empty same-owner visible side grid cells with measured depth, leave existing cells untouched','S1_mask'),
 ('S3_replace','replace invalidated side depths at paired cells, retaining all other labels','S2_depth')]]
plan=dict(status='CPU_PLANNING_ONLY_GPU_PAUSED',scene=65,training_times=160,held_out_times=39,inputs={p:sha(p) for p in files},
 baseline_25k=pause['sha'],partial_updates=pause['partial'],resume_old_queue=False,front=frontq,
 focus={k:front['groups'][k] for k in ('a3','a17')},side=cand,front_windows=windows,
 native_grid=[480,320],meter_scale=side['model_units_per_m'],planned=series,
 constraints=['Original initialization at step zero for comparisons. Match sampler, update horizon, checkpoints, camera, resolution, growth, masks outside intervention, RGB and deletion losses. Do not alter registration or test split.',
 'Check pre-mask pixel-center transformation through native raster and source remap, depth scale, ownership and z-buffer. Compare old and new non-target pixels and per-loss gradients on the same real batches. No images from evaluation used for supervising.',
 'S1_mask is a side-depth experiment label. Keep original loss weighting on the first depth trial. For S2 compare to a paired mask-only reference including when not selected. Later actor balancing is a separate intervention.',
 'Inspect early trajectory at 600,1200,2000,5000. Do not promote changes without separately checking actor-equal and beam-pooled errors, static road and paired deletions, vehicle coverage and registration including failures.'],
 measures=['Per camera and actor by time. Track per-actor mean, micro counts and leave-one-actor-out; a3-heavy side supervision.','Same 48 eligible pairs and 6359 beams, 54 total. Retain failures, success and <=2px over all eligible, mean and P95 on shared successes.','RGB signed residual against real, target-only and composed depths, near/surface/far mass and alpha. 890 static road rays and synchronized a3 removal.'])
out=base/'diagnosis/planning/contract.json'
data=(json.dumps(plan,ensure_ascii=False,allow_nan=False,indent=1)+'\n').encode()
if out.exists():assert out.read_bytes()==data
else:out.write_bytes(data)
print(plan['status'],plan['front']['negative'],a['guarded_empty'],sha('diagnosis/planning/contract.json'))

