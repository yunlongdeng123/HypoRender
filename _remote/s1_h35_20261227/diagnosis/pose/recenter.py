"""Check motion of the ZNCC search centers using the SAME held-out 3D returns.
This is a change of test coordinates, never a replacement of the physical benchmark."""
from observations import *
import alignment as a
from PIL import Image
sys.path.insert(0,str(B/'coord/vehicle_depth'))
import audit as z
VD=B/'coord/vehicle_depth'
PINS=g.read(B.parent/'s1_registration_20261227/records/replay.json')
assert sha(M/'omni/complete.json')==PINS['omni_proof']
OM={Path(m['path']).stem:m for m in g.read(M/'omni/complete.json')['rows']}
def read_image(path,pin):
    assert sha(path)==pin
    im=cv2.imread(str(path),1)
    canvas=np.array(Image.fromarray(im[:,:,::-1]).resize((832,555),Image.Resampling.BILINEAR).crop((0,38,832,518)))[:,:,::-1].copy()
    return a.gray(canvas)
def local_ray(key,slot,px,ray,vec,rolled,pin,vel,view,t,clock,im_dt):
    # Match CP subpixel sampling rather than introducing a second calibration offset.
    # vec contains body motion and ego readout from the benchmark.
    axis=vel@view[:3,:3].T
    shift=lambda q:(pin(q)-pin(vec))*[832/480,555/320]
    base=(px+.5)*[832/480,555/320]-[.5,38.5]
    out=dict(published=base,ego_only=base+shift(ray+clock[:,None]*axis),
       global_center=base+shift(ray+(im_dt-t)[:,None]*axis),
       global_raw=base+shift(ray))
    stored[key,slot]=out
stored={}
def recover():
    src=inspect.getsource(record)
    old="pred={k:ray_at(b) for k,b in clocks.items()}"
    assert src.count(old)==1
    src=src.replace(old,old+"\n        local_ray(u['name'],j,px,ray,vec,fixed,pin,vel,view,t[ix],dt,im_offset)")
    scope=dict(globals())
    exec(src,scope)
    source=Path(g.read(g.S/'data/receipt.json')['source'])
    h=hashlib.sha256()
    with source.open('rb') as f:
        for i in range(199):
            hdr=f.read(12);n=struct.unpack('<QI',hdr)[0];buf=f.read(n+4)
            h.update(hdr);h.update(buf)
            if i in {r['raw'] for r in rows}:scope['record'](i,g.pb.Frame.FromString(buf[:-4]))
    assert h.hexdigest()==ref['segment']
def estimate(images,coords):
    patch=[a.patches(gray,xy) for gray,xy in zip(images,coords)]
    f=a.peak(*patch);r=a.peak(*patch[::-1])
    return dict(xy=[f['xy'],r['xy']],ok=bool(f['ok'] and r['ok']),edge=bool(f['edge'] or r['edge']),
       texture=float(min(f['texture'],r['texture'])),peak=float(min(f['peak'],r['peak'])),margin=float(min(f['margin'],r['margin'])),
       px=float(.5*(np.linalg.norm(f['xy'])+np.linalg.norm(r['xy']))),
       valid_pair=int((a.valid(coords[0])&a.valid(coords[1])).sum()))
def run(step):
    recover()
    rows,_,_,proof=z.contract(step)
    selected={r['name']:r for r in rows}
    trial=J/'scale_z'/str(step)/'eval'
    files=g.read(trial/'manifest.json')['files']
    units={}
    for k in g.read(D/'observation.json')['units']:
        row=selected[k];i=row['raw']
        images={'trial':[],'Omni':[],'real':[]}
        for j in [1,3]:
            name=f'{i:03}_{g.CAM[j]}'
            source=W/'s1_d_hires_20261227/rgb'
            key='holdout/physical/'+name+'.u8'
            assert sha(source/key)==g.read(source/'manifest.json')[key]
            arr=np.fromfile(source/key,dtype='B').reshape(640,960,3)
            view=np.array(Image.fromarray(arr).resize((832,555),Image.Resampling.BILINEAR).crop((0,38,832,518)))[:,:,::-1].copy()
            images['real'].append(a.gray(view))
            images['trial'].append(read_image(trial/'corrected'/(name+'.png'),files[name+'.png']['corrected']))
            images['Omni'].append(read_image(M/'omni/renders'/(name+'.png'),OM[name]['sha256']))
        observations={}
        allmodes=list(stored[k,1])
        center_safe={model:(a.valid(stored[k,1][model])&a.valid(stored[k,3][model])) for model in allmodes}
        common=np.logical_and.reduce(list(center_safe.values()))
        for mode in ['published_all']+allmodes:
            keep=center_safe['published'] if mode=='published_all' else common
            model='published' if mode=='published_all' else mode
            xy=[stored[k,j][model][keep].astype('f') for j in [1,3]]
            orig=[stored[k,j]['published'] for j in [1,3]]
            shifts=np.stack([stored[k,j][model][keep]-stored[k,j]['published'][keep] for j in [1,3]])
            assert len(xy[0])==len(xy[1])==int(keep.sum())
            predictions=(shifts[1]-shifts[0])
            ax=[np.array([832,480])-u.max(0) for u in xy]
            assert all(np.all(v.min(0)>8.) and np.all(gap>9.) for v,gap in zip(xy,ax)),(k,mode,ax)
            m={name:estimate(im,xy) for name,im in images.items()}
            m['common_observations']=int(keep.sum())
            m['eligible_before_intersection']=int(center_safe[model].sum())
            if keep.sum()<30:
                for name in images:m[name]['ok']=False
            m.update(predicted_xy=predictions.mean(0).tolist(),
                     predicted_xy_std=predictions.std(0).tolist(),
                     max_query_change_px=float(np.linalg.norm(shifts,axis=2).max()))
            observations[mode]=m
        for name,t in [('real',0),('trial',2),('Omni',3)]:
            base=observations['published_all'][name]
            before=row['px'][t]
            assert base['ok']==(before is not None)
            if before is not None:assert abs(base['px']-before)<1e-6
        units[k]=dict(n=row['usable'],actor=row['actor'],by_mode=observations)
        print(k,'trial',[(m,round(p['trial']['px'],2),p['trial']['ok']) for m,p in observations.items()])
    result={}
    for actor in ['a3','a17']:
        subset=[q for q in units.values() if q['actor']==actor]
        result[actor]={}
        for mode in subset[0]['by_mode']:
            result[actor][mode]={}
            for name in ['real','trial','Omni']:
                views=[v['by_mode'][mode][name] for v in subset]
                ok=[p['px'] for p in views if p['ok']]
                pair=[(p['px'],v['by_mode']['published_all' if mode=='published_all' else 'published'][name]['px']) for p,v in zip(views,subset) if p['ok'] and v['by_mode']['published'][name]['ok']]
                result[actor][mode][name]=dict(n=len(views),ok=len(ok),under2=sum(px<=2 for px in ok),edge=sum(p['edge'] for p in views),
                    eligible=sum(p['valid_pair'] for p in views),original_samples=sum(v['n'] for v in subset),
                    successful_mean=float(np.mean(ok)) if ok else None,common_count=len(pair),
                    paired_before_after=np.mean(pair,axis=0)[::-1].tolist() if pair else None)
            print(actor,mode,result[actor][mode])
    # Actor-level directional agreement of measured shifts with geometric prediction.
    # No free parameter enters any correction. Diagnostic scalar beta is a zero-intercept fit.
    directional={}
    for actor in ['a3','a17']:
        byname={}
        for name in ['real','trial','Omni']:
            pairs=[]
            for row in units.values():
                v=row['by_mode']
                if row['actor']!=actor or not v['published'][name]['ok']:continue
                f,r=np.array(v['published'][name]['xy'])
                pairs.append((np.array(v['global_raw']['predicted_xy']),(f-r)*.5))
            if not pairs:continue
            g0,sig=np.stack([p[0] for p in pairs]),np.stack([p[1] for p in pairs])
            byname[name]=dict(n=len(pairs),direction_fitted_scale=float((g0*sig).sum()/(g0*g0).sum()),
              mean_expected_xy=np.mean(g0,0).tolist(),mean_observed_xy=np.mean(sig,0).tolist(),
              mean_distance_to_prediction=float(np.linalg.norm(g0-sig,axis=1).mean()))
        directional[actor]=byname
    z.output(D/f'correlation_{step}.json',dict(step=step,script=sha(__file__),observations=sha(D/'observation.json'),
        directional=directional,inputs=proof,omni=sha(M/'omni/complete.json'),units=units,groups=result,notes=[
        'RGB arrays are unchanged. These tests move only query coordinates, not the scene, calibration or cameras. Use the same beam IDs. published_all retains every original query. Other modes including published use the common valid 3-pixel padded border after all shifts and require >=30 shared rays. Eligibility and collateral exclusions are reported.',
        'Published = per-line ego and measured target compensation. ego_only = query at target line-time motion while removing ego readout from the reference projection. global_center = center-pose camera with target compensated to camera pose timestamp. global_raw = center-pose camera projecting the measured return without further motion.',
        'Each pixel adjustment is the signed pinhole projection change from the rolled reference. It preserves CP calibration offsets. Predicted_xy is mean right-minus-front query change, positive x right, positive y down on the 832x480 canvas.',
        'directional compares (forward - reverse)/2 with global_raw geometry on the same successful published support. Scale near 1 tracks the predicted displacement; 0 has no component in that direction. It is descriptive only, never applied to coordinates.',
        'Only bidirectionally confident results enter means. The support is fixed by observations. Baseline status and accepted displacements agree with the original scores. These are benchmark sensitivities, not improvements in the observed images or geometry.']))
if __name__=='__main__':run(int(sys.argv[1]))
