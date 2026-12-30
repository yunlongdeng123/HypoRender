#!/root/autodl-tmp/envs/hyporender-cpu/bin/python -IB
"""Replay scene 065 physical center alignment. No training, GPU, torch.load or model rendering.

CUDA_VISIBLE_DEVICES='' ionice -c3 ./motion_effect.py --check
CUDA_VISIBLE_DEVICES='' ionice -c3 ./motion_effect.py --paired --write
CUDA_VISIBLE_DEVICES='' ionice -c3 ./motion_effect.py --paired --verify

--check reads I10 and frozen clock definitions only. --paired requires the closed S10 10K export.
No output files by default. --write creates the immutable motion_effect.json for the paired run.
"""
import argparse,ast,hashlib,json,math,os,sys,textwrap,shutil
from pathlib import Path
from types import SimpleNamespace
from collections import Counter

if not __debug__ or not sys.flags.isolated or not sys.dont_write_bytecode:
    raise RuntimeError('Use -IB with assertions enabled')
os.environ['CUDA_VISIBLE_DEVICES']=''
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
if os.nice(0)<19:
    os.nice(19-os.nice(0))
os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
SRC=Path(__file__).resolve()
HERE=SRC.parent
PRIOR=HERE.parent/'s1_robust_20261230'
TARGET=HERE/'motion_effect.json'
W=Path('/root/autodl-tmp/_wsjob')
I=W/'s1_identity_20261230'
S=W/'s1_scan_20261230'
R=I/'runtime'
def digest(b):
    return hashlib.sha256(b).hexdigest()
def frozen(p,h):
    b=p.read_bytes()
    assert digest(b)==h,p
    return json.loads(b)
assert min(shutil.disk_usage(p).free for p in ('/',I,HERE))>10**10
REF=frozen(PRIOR/'timing_evidence.json','ccf0da5e37d363be72b4ca170fd42cb779015445191c9c913c423e034c12a25f')
TEST=frozen(HERE/'scan_test.json','ab7092a41a8ba620b1c10ebbe2b14edba39414468094b44224d73c349cd02697')
PINS=REF['sources']
for path,h in [(PRIOR/'trajectory.py',PINS['trackbank']),(PRIOR/'timing_evidence.py',PINS['code']),
               (HERE.parent/'s1_unified_20261223/clock_check.py',PINS['clock']),
               (HERE/'scan_clock.py',TEST['sha']['source']),(HERE/'test_scan.py',TEST['sha']['test'])]:
    assert digest(path.read_bytes())==h,path
sys.path[:0]=[str(HERE),str(PRIOR)]
import scan_clock as sc
import trajectory as tr
import timing_evidence as ev
from timing_evidence import clock,read,sha,fl,norm,np,project,compose
assert ev.R==tr.R==sc.BASE==R and len(os.sched_getaffinity(0))==1
assert sha(ev.FRAME)==PINS['frames'] and sha(R/'views.json')==PINS['views'] and sha(PRIOR/'common.json')==PINS['mapping']
assert sha(R/'base_code/editable_models.py')==TEST['sha']['original']==sc.MODEL
assert TEST['sha']['timing']==sha(ev.TARGET)
assert clock.SOURCES['065'][-1]==PINS['tfrecord']
cfg=read(R/'config_C.json')
T=np.loadtxt(R/'inputs/transform_matrix.txt')
scale=norm(T[:3,0])
basis=T[:3,:3]/scale
dz=np.asarray(read(R/'inputs/s1_dz.json')['dz_m'])
np.testing.assert_allclose(basis.T@basis,np.eye(3),atol=1.e-8)
assert cfg['editable_pose_translation_bound_m']==.1 and cfg['editable_freeze_pose_until']==500
ids=cfg['dynamic_actor_ids']
active={f'a{code-1}':j for j,code in enumerate(ids)}
roster=read(R/'evidence/actor_roster.json')
common=REF['common']
aliases={roster[str(int(tag[1:])+1)]:tag for tag in common}
assert len(aliases)==14 and set(common)==set(active)-{'a13','a18'}

def load_models(paired):
    # Stream the legacy gzip serializations with the frozen inert decoder.
    # Only TrackBank fields and the optimizer's update counter are materialized.
    key,bank=tr.get_bank()
    assert key==PINS['checkpoint']
    states={'I10':bank}
    metadata={'I10':dict(checkpoint=key,runtime=sha(R/'base_code/editable_models.py'))}
    if paired:
        assert shutil.disk_usage(S).free>10**10
        done=read(S/'READY_FOR_CPU.json')
        stop=read(S/'STOP_AT_10000.json')
        fit=Path(stop['fit'])
        assert fit.resolve()==fit and fit.parent==S
        ck=fit/'10000/complete_010000.pt'
        receipt=read(ck.with_suffix('.pt.json'))
        manifest=read(S/'F10/manifest.json')
        proof=read(fit/'F10.json')
        r=S/'runtime'
        assert stop['step']==done['step']==receipt['step']==manifest['step']==10000
        assert stop['hardware']['pins']==sha(S/'bound.json')
        assert receipt['method']=='SH' and receipt['bytes']==ck.stat().st_size and receipt['status']=='COMPLETE_STATE_SAVED'
        assert proof['manifest']==sha(S/'F10/manifest.json') and sha(fit/'F10.json')==done['proof']
        assert proof['updates']==0 and proof['views']==manifest['views']==len(manifest['files'])==597
        assert manifest['views_sha']==sha(r/'views.json')==PINS['views']
        assert manifest['checkpoint']==proof['checkpoint']==stop['checkpoint']==done['checkpoint']==receipt['sha256']==sha(ck)
        for k in ['config_C.json','inputs/transform_matrix.txt','inputs/s1_dz.json','evidence/actor_roster.json']:
            assert sha(r/k)==sha(R/k),k
        for k,p in [('patched','base_code/editable_models.py'),('render','code/rendering.py'),('scan_inputs','base_code/scan_inputs.json')]:
            assert sha(r/p)==TEST['sha'][k]
        # Use the original strict decoder with the candidate runtime's own source/protocol digests.
        from types import FunctionType
        decode=FunctionType(tr.decode.__code__,dict(tr.decode.__globals__,R=r))
        new=decode(ck)
        for k in ('available','base_positions','base_quaternions','reliable_body','half_dims'):
            assert np.array_equal(bank[k],new[k]),k
        states['S10']=new
        metadata['S10']=dict(checkpoint=receipt['sha256'],runtime=TEST['sha']['patched'])
    for tag,s in states.items():
        assert s['residual'].shape==(199,16,6) and np.isfinite(s['residual']).all()
        assert int(s['n_updates'])==10000-cfg['editable_freeze_pose_until']
        metadata[tag].update(updates=int(s['n_updates']),residual_sha256=digest(s['residual'].tobytes()))
    return states,metadata

def anchors(bank):
    # Reuse the exact scalar implementation that generated the scan runtime's device lookup.
    payload=sc.payload()
    assert digest(payload)==TEST['sha']['scan_inputs']
    doc=json.loads(payload)
    assert doc['ids']==ids and doc['tracks']==[roster[str(i)] for i in ids]
    method,=[n for n in ast.parse(textwrap.dedent(sc.METHODS)).body if getattr(n,'name',None)=='_scan_plan']
    env={'math':math}
    exec(compile(ast.Module(body=[method],type_ignores=[]),'_scan_plan','exec'),env)
    obj=SimpleNamespace(_scan_start=doc['starts_us'],_scan_offset=doc['offsets'])
    plan={(i,name):env['_scan_plan'](obj,i,t[0]-doc['starts_us'][i]*1.e-6)
          for i,ts in enumerate(doc['times']) for name,t in zip(ev.CAM,ts)}
    assert len(plan)==597
    tracks={a:{} for a in common}
    for i,f in enumerate(read(ev.FRAME)):
        E=np.asarray(f['T_world_from_ego'])
        for o in f['objects']:
            a=aliases.get(o['track_id'])
            if a is None:continue
            j=active[a]
            xyz=clock.world(E,np.asarray(o['center_vehicle']))
            tau=ev.sample_offset(o['center_vehicle'])
            assert tau==doc['offsets'][i][j]
            np.testing.assert_allclose(clock.world(T,xyz+[0.,0.,dz[i]]),bank['base_positions'][i,j],atol=3e-6,rtol=0)
            tracks[a][i]=(int(f['timestamp_us']),tau,xyz)
    for a in common:
        assert sorted(tracks[a])==np.flatnonzero(bank['available'][:,active[a]]).tolist()
    return tracks,plan

def replay(states):
    tracks,plan=anchors(states['I10'])
    logits={m:s['residual'][:,:,:3].astype(float) for m,s in states.items()}
    def xyz_delta(model,j,i,k,w):
        # Translation is in normalized-world axes, bounded *after* interpolating logits.
        z=(1.-w)*logits[model][i,j]+w*logits[model][k,j]
        return np.tanh(z)@basis*cfg['editable_pose_translation_bound_m']
    views={(v['raw'],v['camera']):v for v in read(R/'views.json')}
    old=[]
    entries=[]
    for i,f in clock.records(*clock.SOURCES['065']):
        imgs={im.name:im for im in f.images}
        sensors={}
        t0=f.timestamp_micros*1.e-6
        for cal in f.context.camera_calibrations:
            if cal.name>3:continue
            s=clock.Sensor(cal,imgs[cal.name],t0)
            v=views[i,ev.CAMS[cal.name-1]]
            assert s.t==v['timestamp_s']-t0 and v['frame_timestamp_us']==f.timestamp_micros
            K=np.diag([2.,2.,1.])@v['K']
            P=np.array(v['T_source_world_from_camera'])
            P[2,3]-=dz[i]
            np.testing.assert_allclose(P,compose(s,s.t),atol=1e-8,rtol=0)
            sensors[ev.CAM[cal.name-1]]=(s,v,K,P)
        native=np.loadtxt(R/f'inputs/pose/0065{i:03}.txt')
        native[2,3]-=dz[i]
        _,extr=ev.read_named_camera_calibration(R/f'inputs/calib/0065{i:03}.txt',[0])
        native=native@np.linalg.inv(extr[0])
        for o in f.laser_labels:
            a=aliases.get(o.id)
            name=o.most_visible_camera_name
            if a is None or name not in sensors:continue
            if not (o.metadata.HasField('speed_x') and o.metadata.HasField('speed_y')):continue
            if not o.HasField('camera_synced_box') or o.camera_synced_box.length<=0:continue
            s,v,K,P=sensors[name]
            x=clock.center(o.camera_synced_box)
            t,z,uv=s.observed(x)
            if not (z>0 and 0<=uv[0]+.5<s.c.width and 0<=uv[1]+.5<s.c.height):continue
            speed=math.hypot(o.metadata.speed_x,o.metadata.speed_y)
            row=dict(actor=a,raw=i,camera=name,speed_mps=fl(speed),speed_group='fast' if speed>=4 else 'slow')
            old.append(row)
            j=active[a]
            track=tracks[a]
            stamp,tau,p=track[i]
            assert stamp==f.timestamp_micros and o.type==1
            try:
                if i+1 not in track:raise ev.Unsupported('no_next_current')
                if abs(track[i+1][0]-stamp-100000)>5000:raise ev.Unsupported('gap_current')
                frac=(v['model_timestamp']+1.98)/.02-i
                assert 0<frac<1 and states['I10']['available'][round(i+frac),j]
                ib=p*(1-frac)+track[i+1][2]*frac
                ip=ib+xyz_delta('I10',j,i,i+1,frac)
                k,w=ev.segment(i,s.t,track)
                u,b,weight,inv=plan[i,name][j]
                assert (u,b)==(i,k) and abs(w-weight)<1.e-12 and k!=i
                sb=(1.-weight)*p+weight*track[k][2]
                column=ev.interpolate(i,t,track)
                solved_t=ev.solve(i,track,s)
                solved=ev.interpolate(i,solved_t,track)
                rot,origin=s.ego(t)
                ref=rot@x+origin
                target=project(compose(s,t),K,ref)
                # Recreate all fields of the original report, including its distinct native-front diagnostic.
                estimates=[p,ib,ip,sb,column,solved]
                cams=[P,P,P,P,compose(s,t),compose(s,solved_t)]
                pix=[norm(project(C,K,y)-target) for C,y in zip(cams,estimates)]
                if name=='FRONT':
                    row['native_train_px']=fl(norm(project(native,K,p+xyz_delta('I10',j,i,i,0.))-uv/2))
                row.update(reason='paired',world_cm={q:fl(100*norm(y-ref)) for q,y in zip(ev.METHODS,estimates)},
                           pixel_960={q:fl(xy) for q,xy in zip(ev.METHODS,pix)},
                           clock_ms={q:fl(dt*1000) for q,dt in zip(['scan','pose','column','solved','solver_abs_error'],
                                                            [tau,s.t,t,solved_t,abs(solved_t-t)])},
                           current_fraction=fl(frac),pose_segment=[fl(k),fl(w)],
                           solved_segment=[fl(x) for x in ev.segment(i,solved_t,track)])
            except ev.Unsupported as exc:
                row['reason']=str(exc)
                continue
            centers=dict(I10_initial=ib,I10_trained=ip,S10_initial=sb)
            if 'S10' in states:
                assert states['S10']['available'][i,j]
                centers['S10_trained']=sb+xyz_delta('S10',j,i,k,weight)
            entries.append(dict(actor=a,camera=name,raw=i,speed=row['speed_group'],
                                world_cm={m:(y-ref)*100 for m,y in centers.items()},
                                pixel_960={m:project(P,K,y)-target for m,y in centers.items()}))
    fingerprint=digest(json.dumps(old,sort_keys=True,allow_nan=False,separators=(',',':')).encode())
    assert fingerprint==PINS['rows'],('reference replay mismatch',fingerprint)
    assert len(entries)==len(set((q['actor'],q['raw'],q['camera']) for q in entries))==1929
    assert len(old)==1947 and ev.group(old)==REF['paired']
    assert all(ev.group([r for r in old if r['actor']==tag])==REF['actors'][tag] for tag in common)
    return entries

def measure(rows,key):
    vec={m:np.asarray([r[key][m] for r in rows]) for m in rows[0][key]}
    error={m:norm(v) for m,v in vec.items()}
    stats={m:ev.distribution([fl(z) for z in v]) for m,v in error.items()}
    gap=vec['S10_initial']-vec['I10_initial']
    energy=float(np.sum(gap*gap))
    def slope(d):
        return fl(np.sum(gap*d)/energy) if energy>1.e-12 else None
    corrections={}
    for model in ('I10','S10'):
        initial=model+'_initial'
        trained=model+'_trained'
        if trained not in vec:continue
        delta=vec[trained]-vec[initial]
        gain=error[initial]-error[trained]
        corrections[model]=dict(movement_p50=fl(np.median(norm(delta))),
             initial_minus_trained_p50=fl(np.median(gain)),improved=int((gain>0).sum()),
             projected_on_scan_minus_old=slope(delta))
    out=dict(error=stats,correction=corrections,initial_gap_p50=fl(np.median(norm(gap))))
    if 'S10_trained' in vec:
        final=vec['S10_trained']-vec['I10_trained']
        paired=error['I10_trained']-error['S10_trained']
        out.update(trained_gap_p50=fl(np.median(norm(final))),retained_gap_slope=slope(final),
                   trained_I10_minus_S10_p50=fl(np.median(paired)),S10_closer=int((paired>0).sum()))
    return out

def summarize(rows):
    data=dict(n=len(rows),actors=len(set(x['actor'] for x in rows)))
    if rows:
        for key in ['world_cm','pixel_960']:
            data[key]=measure(rows,key)
    return data

def report(paired):
    states,meta=load_models(paired)
    print('Verified pose tensors',list(states),tr.budget(),flush=True)
    rows=replay(states)
    groups={}
    for speed in ['all','fast','slow']:
        groups[speed]={}
        for cam in ['all',*ev.CAM]:
            sub=[r for r in rows if (speed=='all' or r['speed']==speed) and (cam=='all' or r['camera']==cam)]
            d=summarize(sub)
            ref=REF['paired'][speed][cam]
            assert len(sub)==ref['n']==TEST['reference'][speed][cam]['n']
            if sub:
                for metric in ['world_cm','pixel_960']:
                    for m,k in [('I10_initial','current_base'),('I10_trained','current_learned'),('S10_initial','scan_pose')]:
                        assert d[metric]['error'][m]==ref[metric][k],(m,metric,d[metric]['error'][m],ref[metric][k])
                    assert abs(d[metric]['error']['S10_initial']['mean']-TEST['reference'][speed][cam][metric])<.003
            groups[speed][cam]=d
    actors={a:summarize([r for r in rows if r['actor']==a]) for a in common}
    assert sum(v['n'] for v in actors.values())==1929
    keys=[[x['actor'],x['raw'],x['camera']] for x in rows]
    return dict(schema='scene065.motion_effect.v1',status='PASS_PAIRED' if paired else 'PASS_CONTROL_ONLY',
                script=sha(SRC),steps=10000,scene='065',models=meta,reference=sha(ev.TARGET),
                frozen=REF['sources'],scan_test=sha(HERE/'scan_test.json'),scan_pins=TEST['sha'],
                replay=dict(original_rows_sha256_verified=True,verified_all_reference_groups=True,
                            support_sha256=digest(json.dumps(keys,separators=(',',':')).encode()),
                            eligible=1947,paired=len(rows),excluded=REF['paired']['all']['all']['exclude']),
                paired=groups,actors=actors,definitions=[
                    'One most-visible physical camera per synchronized label. Fixed 14-vehicle intersection. Fast is at least 4 m/s. Observations pooled equally.',
                    'Both evaluated at the physical center-exposure camera. Legacy training front keeps raw time. I10 uses the original model clock. S10 uses the per-vehicle scan bracket. No rolling-shutter correction in either prediction.',
                    'The camera-synced reference is transformed to world at the measured column time. world_cm is Euclidean center separation. pixel_960 is Euclidean rectified 960x640 projection separation.',
                    'Initial and trained centers use the same base annotation knots. The bounded center translation is tanh of interpolated checkpoint logits, rotated to metric world axes. Artificial per-frame z shift cancels. Rotation leaves the center fixed.',
                    'Positive initial_minus_trained is improvement. Let g = S10_initial - I10_initial. projected_on_scan_minus_old = sum(learning_delta dot g)/sum(g dot g). A value of 1 for I10 would reproduce the scan displacement along this direction.',
                    'retained_gap_slope projects S10_trained - I10_trained on g. Zero indicates cancellation of the component parallel to the initial clock change. Large displacements have more influence. This is not a percent of observations.',
                    'The synchronized boxes are a sensor-alignment reference. Learned rigid centers can shift with object geometry. These differences are not independently measured trajectory error or image quality.'])

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    g=ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--check',action='store_true')
    g.add_argument('--paired',action='store_true')
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument('--write',action='store_true')
    mode.add_argument('--verify',action='store_true')
    opts=ap.parse_args()
    if opts.check and (opts.write or opts.verify):
        ap.error('Control replay is read only. Use --paired after S10 is complete.')
    d=report(opts.paired)
    data=(json.dumps(d,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode()
    assert len(data)<200000 and 'torch' not in sys.modules
    if opts.write and not TARGET.exists():
        assert TARGET.resolve()==TARGET and shutil.disk_usage(HERE).free>10**10
        with TARGET.open('xb') as f:f.write(data)
    if opts.write or opts.verify:
        assert TARGET.read_bytes()==data
    for speed in ['all','fast','slow']:
        g=d['paired'][speed]['all']
        for metric in ['world_cm','pixel_960']:
            vals=g[metric]
            print(speed,g['n'],metric,'p50', {m:v['p50'] for m,v in vals['error'].items()},
                  'projected',{m:v['projected_on_scan_minus_old'] for m,v in vals['correction'].items()},
                  'retained',vals.get('retained_gap_slope'))
    print(d['status'],digest(data),len(data),tr.budget(),flush=True)

if __name__=='__main__':
    main()
