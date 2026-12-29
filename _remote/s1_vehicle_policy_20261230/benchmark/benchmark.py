"""Native RGB and geometry on the 117 physical S1 views, read-only except --write.

python3 -IB benchmark.py /root/autodl-tmp/_wsjob/<job>/score/U25 --write
python3 -IB benchmark.py /root/autodl-tmp/_wsjob/<job>/score/V25 --write
python3 -IB benchmark.py --fixture Z25 --write
python3 -IB benchmark.py --fixture Q10 --write

Runs geometry and image scoring sequentially in the project CPU and
drivingeditor interpreters. Checkpoints are streamed for SHA only.
"""
from pathlib import Path
import argparse, hashlib, json, os, re, subprocess, sys, tempfile
from collections import Counter

os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['PYTHONDONTWRITEBYTECODE']='1'
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[name]='1'
if os.nice(0)<18:
    os.nice(18-os.nice(0))
os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
sys.dont_write_bytecode=True
if not __debug__:
    raise RuntimeError('Python assertions required')

HERE=Path(__file__).resolve().parent
R=HERE.parents[1]
W=Path('/root/autodl-tmp/_wsjob')
B=R/'s1_vehicle_b6_20261229'
H=R/'s1_h35_20261227'
O=R/'s1_registration_20261227'
C=R/'s1_vehicle_density_20261228'
OM=W/O.name/'omni'
Z25=W/H.name/'scale_z/25000/eval'
Q10=W/'s1_vehicle_joint_20261229/score/Q10'
PHOTO=H/'scale_z/photo_omni/omni40.json'
CPU='/root/autodl-tmp/envs/hyporender-cpu/bin/python'
TORCH='/root/autodl-tmp/envs/drivingeditor/bin/python'
PINS={
    B/'stage_geometry.py':'ebd6ff41077722dd5c6aac4be2cf687c3792b121ab72ea26163b8816cd70f590',
    B/'score/fixed_pair.py':'934aa5585e20569bfca5dcb1d1c83445009e7a8a53a8b0ac31767703f47cd6a8',
    H/'scale_z/views/capture.py':'8e2025823e2b6b05773c505004296cb21f9bb8585804f76c9d5ecb3e8a28ff04',
    H/'scale_z/views/bindings.py':'333d7c2627e55ca577ff3ac557a9f7cad0938451dc37e5d2b287ebebb4c6d51b',
    H/'init_eval/photo.py':'5ba48a5a9f4395cab94013d31e1aa0ffeca6bdcbeb7eac86fe31cd4fed2de7f1',
    R/'s1_d_hires_20261227/native_eval.py':'5871d1dcce86d658ee7cd0021326a084c1f4d580eb9e136a80d0b0911b3e9cda',
    R/'s1_d_hires_20261227/hires_color.py':'e07839d0455b4fb25ad915c37ac6720238e721f11b8706971df82b79149f8b06',
    O/'records/depth.json':'6007612996d67641c51bb9416fc69402c17c1b006fb283cca2117fc5bbd5a72a',
    O/'records/registration.json':'698ac9567717c51ffd2a141f26d5b31b8dd1b559b52ea2aae86cece2ce88497e',
    OM/'complete.json':'4e53f8878aae5f8788daa05a50dc9b7795d305979792434d2648350ee7ef7f89',
    PHOTO:'59548a220f54e18474ee0b447b2578516d7fc026ad4072fdd16e644b8ef38566',
    C/'quality.json':'308e94b05358d4b29607c1d8de90a6362717ecd686fc76ad2ce582a82550c972',
    W/'s1_d_hires_20261227/rgb/manifest.json':'4f38d8ff46a098a46573d4a2b3bf3a991cb03bae562c3531863420c4fe8b096b'
}

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):
            h.update(b)
    return h.hexdigest()

def read(p):
    return json.loads(p.read_bytes())

def evidence(root):
    assert root.is_dir() and root.resolve()==root and root.is_relative_to(W)
    if root==Z25:
        tag,job='Z25',W/H.name
    else:
        assert root.parent.name=='score' and root.parent.parent.parent==W
        tag,job=root.name,root.parent.parent
        assert re.fullmatch('[UV](10|15|20|25)',tag) or root==Q10,tag
        if tag[0]=='U':
            assert job==W/B.name
        if tag[0]=='V':
            assert job not in (W/B.name,W/H.name,Q10.parent.parent)
    step=int(tag[1:])*1000
    sys.path.insert(0,str(H/'scale_z/views'))
    import bindings as z
    assert Path(z.__file__).resolve()==H/'scale_z/views/bindings.py'
    p=root/'manifest.json'
    before=sha(p)
    m=z.verify(root,str(step),full=False)
    assert m['step']==step and m['formal'] and m['cameras']==list(z.CAM)
    assert set(m['files'])=={f'{i:03}_{c}.png' for i,c in z.stages(step)}
    assert set(m['depth'])=={f'{i:03}_{c}.npz' for i in (69,79,84,94,119,134,154,174,194)
                           for c in (['CAM_FRONT','CAM_FRONT_RIGHT'] if i<100 else ['CAM_FRONT_RIGHT'])}
    assert set(m['body'])=={f'{i:03}_{c}.npz' for i in (39,44,49,54) for c in z.CAM[:2]}
    stage=job/'scale_z'/str(step)
    ck=stage/'run'/f'complete_{step:06d}.pt'
    assert str(ck)==m['checkpoint_path']
    info=read(ck.with_suffix('.pt.json'))
    assert info['status']=='COMPLETE_STATE_SAVED' and info['step']==step and info['sha256']==m['checkpoint']
    assert info['bytes']==ck.stat().st_size and sha(ck)==m['checkpoint'],'checkpoint changed'
    if root==Q10:
        assert m['checkpoint']=='602e4e9ba8c7aa3a858941fb3ad3d11bf6fc1362ceb95c2c00d2e16565bf275d'
    elif root==Z25:
        assert m['checkpoint']=='80059b874abc73895fdfe7e2be8ebb2975a393038342204a86ad0defabc72c30'
    else:
        s=read(stage/'stage.json')
        assert s['sha256']==m['checkpoint'] and s['kind']=='formal'
        assert (s['first'],s['last'],s['updates'])==(step-4999,step,5000)
        assert s['counters']['optimizer_updates']==step and not s['counters']['smoke']
    for folder in ['rays','body','depth']:
        for f,h in m[folder].items():
            assert sha(root/folder/f)==h,f
    ref=read(OM/'complete.json')
    assert ref['trained_on_all_597'] and ref['steps']==40000 and ref['model_updates']==0
    assert ref['checkpoint']==read(PHOTO)['checkpoint']
    assert [(r['raw'],r['camera']) for r in ref['rows']]==z.stages(step)
    assert sha(p)==before
    return dict(tag=tag,step=step,root=str(root),manifest=before,checkpoint=m['checkpoint'],
                bytes=info['bytes'],views_sha=m['views_sha'],offsets=m['offsets'],plan=m['plan'],
                ray_index=m['ray_index'],omni_checkpoint=ref['checkpoint'],native_views=117,
                rays=len(m['rays']),deletions=len(m['depth']),body=len(m['body']))

class Trial:
    def __init__(self,root,tag):
        self.root=root
        self.tag=tag
        self.info=read(root/'manifest.json')
        self.step=self.info['step']

    def png(self,i,c):
        p=self.root/f'{i:03}_{c}.png'
        v=self.info['files'][p.name]
        assert (v['raw'],v['camera'])==(i,c) and v['native_path']==str(p)
        assert sha(p)==v['native'],p
        return p

    def path(self,key):
        p=self.root/'rays'/key
        assert sha(p)==self.info['rays'][key]
        return p


def image_scores(trial):
    sys.path.insert(0,str(H/'init_eval'))
    from photo import n,vis,torch,np,cv2,lp
    assert not torch.cuda.is_initialized()
    assert torch.get_num_threads()==torch.get_num_interop_threads()==cv2.getNumThreads()==1
    photo=read(PHOTO)
    omni=read(OM/'complete.json')
    frozen=read(C/'quality.json')
    assert frozen['omni']==photo['manifest']==PINS[OM/'complete.json']
    assert frozen['order']==['A','P05','Z25','Omni']
    assert photo['weights']==frozen['weights']==vis.WEIGHTS
    ref={(v['raw'],v['camera']):v for v in photo['views']}
    assert len(ref)==117
    cases={r['key']:r for r in frozen['rows']}
    assert len(cases)==377
    views=n.cap.views()
    rgb=read(W/'s1_d_hires_20261227/rgb/manifest.json')
    actors=read(W/H.name/'coord/D/runtime/config_C.json')['dynamic_actor_ids']
    assert len(actors)==16
    names={'CAM_FRONT':'F','CAM_FRONT_LEFT':'L','CAM_FRONT_RIGHT':'R'}
    net=vis.network()
    per_image=[]
    per_crop=[]
    excluded=Counter()
    def bounds(u,limit):
        a,b=int(u.min()),int(u.max())
        length=min(limit,max(96,b-a+1+24))
        start=min(limit-length,max(0,(a+b+1-length)//2))
        return start,start+length
    for ix,v in enumerate(omni['rows']):
        raw,cam=v['raw'],v['camera']
        row=views[raw,cam]
        assert not row['train'] and v['image_index']==3*raw+list(names).index(cam)
        np.testing.assert_allclose(v['K'],np.diag([2.,2.,1.])@row['K'],rtol=0,atol=1e-8)
        p=trial.png(raw,cam)
        stamp=trial.info['files'][p.name]['model_timestamp']
        assert abs(stamp-row['model_timestamp'])<1e-6
        for key in ('instance','semantic','valid'):
            assert sha(Path(row[key]))==row['input_sha256'][key]
        gt,valid=n.gt_for(row)
        assert hashlib.sha256(gt.tobytes()).hexdigest()==rgb['holdout/physical/'+p.stem+'.u8']
        labels=cv2.imread(row['instance'],-1)
        sem=np.load(row['semantic'],allow_pickle=False)
        valid0=cv2.imread(row['valid'],0)>0
        assert np.array_equal(valid[::2,::2],valid0)
        im=cv2.imread(str(p),cv2.IMREAD_COLOR)[:,:,::-1].copy()
        assert im.shape==gt.shape==(640,960,3) and im.dtype==np.uint8
        item,_=n.measure(row,gt,valid,[im])
        item['lpips']=lp(net,[gt,im],valid)
        other=ref[raw,cam]
        assert all(item[k]==other[k] for k in ('pixels','support','edge_px','border_px'))
        per_image.append(dict(raw=raw,camera=cam,**{k:[item[k][0],other[k]] for k in ('psnr','ssim_y','lpips')}))
        for t in actors:
            mask=(labels==t)&(sem>=13)&(sem<=18)&valid0
            actor='a'+str(t-1)
            if mask.sum()<128:
                if mask.any():
                    excluded[actor]+=1
                continue
            full=mask.repeat(2,0).repeat(2,1)&valid
            y,x=np.where(full)
            x0,x1=bounds(x,960)
            y0,y1=bounds(y,640)
            key=f'{actor}_{raw:03}_{names[cam]}'
            baseline=cases[key]
            assert baseline['xyxy']==[x0,y0,x1,y1] and baseline['n']==int(full.sum())
            box=np.s_[y0:y1,x0:x1]
            value=round(float(lp(net,[gt[box],im[box]],valid[box])[0]),7)
            if trial.tag=='Z25':
                assert abs(value-baseline['crop_lpips'][2])<2e-5,key
            per_crop.append(dict(actor=actor,key=key,raw=raw,crop_lpips=[value,baseline['crop_lpips'][3]]))
        if (ix+1)%39==0:
            print(trial.tag,'RGB',ix+1,'crops',len(per_crop),file=sys.stderr,flush=True)
    assert dict(excluded)==frozen['under128'] and [r['key'] for r in per_crop]==list(cases)
    assert not torch.cuda.is_initialized()
    def mean(rows,k):
        return np.mean([r[k] for r in rows],axis=0).tolist()
    cars=sorted({r['actor'] for r in per_crop},key=lambda a:int(a[1:]))
    assert len(cars)==15
    by_car={}
    for key in cars:
        data=[r for r in per_crop if r['actor']==key]
        by_car[key]=dict(n=len(data),crop_lpips=mean(data,'crop_lpips'))
    macro=mean(list(by_car.values()),'crop_lpips')
    assert abs(macro[1]-.135644)<2e-6
    summaries={}
    for cam in ('all',*names):
        data=[r for r in per_image if cam in ('all',r['camera'])]
        assert len(data)==(117 if cam=='all' else 39)
        summaries[cam]={k:mean(data,k) for k in ('psnr','ssim_y','lpips')}
        for k,v in summaries[cam].items():
            assert abs(v[1]-photo['summary'][cam][k])<1e-10
    assert abs(summaries['all']['psnr'][0]-trial.info['physical_psnr'])<1e-6
    if trial.tag=='Z25':
        assert abs(macro[0]-.199257)<2e-6
    return dict(whole=summaries,actors=len(cars),crops=377,actor_equal_lpips=macro,
                observation_equal_lpips=mean(per_crop,'crop_lpips'),by_actor=by_car,
                omitted=[f'a{i-1}' for i in actors if f'a{i-1}' not in cars],weights=vis.WEIGHTS,
                views=per_image,vehicle_crops=per_crop)


def geometry(trial):
    sys.path.insert(0,str(B))
    import stage_geometry as g
    from stage_geometry import np
    assert Path(g.__file__).resolve()==B/'stage_geometry.py'
    assert g.cv2.getNumThreads()==1
    fixed=read(O/'records/depth.json')
    assert fixed['order']==['D15','H15','Omni']
    rows=[]
    for row in g.frames(trial):
        if 'px' not in row:
            continue
        name=row['name']
        ref=g.FIXED[name]
        assert row['n']==ref['usable']>=30
        other=ref['metrics']['Omni']
        old=fixed['units'][name]
        assert old['n']==row['n']
        data=g.prior.rays(ref,[trial])
        def marks(prefix):
            alpha=data[prefix+'alpha'][:,:,0,0]
            z=data[prefix+'z'][:,:,0,0]
            ok=(alpha>=.5)
            hit=ok&(abs(z-data['ref'])<=.15+.025*data['ref'])
            return int(ok.all(1).sum()),int(hit.all(1).sum())
        cov,good=marks('')
        solo,solo_good=marks('solo_')
        rows.append(dict(name=name,actor=row['actor'],n=row['n'],raw=row['raw'],
                         px=[row['px'],other['px'] if other['ok'] else None],
                         covered=[cov,old['covered'][2]],good=[good,old['good'][2]],
                         solo_covered=solo,solo_good=solo_good))
    def summary(v):
        px=np.array([x['px'] for x in v],float)
        common=px[np.isfinite(px).all(1)]
        return dict(units=len(v),beams=sum(x['n'] for x in v),
                    success=np.isfinite(px).sum(0).tolist(),le2=(px<=2).sum(0).tolist(),
                    common=len(common),joint_mean_px=common.mean(0).tolist() if len(common) else None,
                    joint_p95_px=np.percentile(common,95,axis=0).tolist() if len(common) else None,
                    covered=np.sum([x['covered'] for x in v],axis=0).tolist(),
                    good=np.sum([x['good'] for x in v],axis=0).tolist(),
                    solo_covered=[sum(x['solo_covered'] for x in v),None],
                    solo_good=[sum(x['solo_good'] for x in v),None])
    all_units=summary(rows)
    assert all_units['units']==48 and all_units['beams']==6359 and all_units['good'][1]==5023
    assert all_units['success'][1]==41 and all_units['le2'][1]==35
    assert {v['name'] for v in rows}==set(fixed['units'])
    if trial.tag=='Q10':
        assert (all_units['good'][0],all_units['solo_good'][0])==(4385,5196)
    if trial.tag=='Z25':
        assert all_units['good'][0]==4151
    groups={actor:summary([x for x in rows if x['actor']==actor]) for actor in sorted({r['actor'] for r in rows})}
    groups['without_a19']=summary([x for x in rows if x['actor']!='a19'])
    groups['a3_raw079']=summary([x for x in rows if x['name']=='079_FR_a3'])
    return dict(all=all_units,groups=groups,rows=rows,road=road(trial,g))

def road(trial,g):
    """Compare the unedited composite at shared beams. Never impute an Omni removal."""
    np=g.np
    d=g.d
    grids=d.grids(d.load_meta())
    obs={(v['raw'],v['camera']):v for v in read(OM/'complete.json')['rows']}
    targets={(v['raw'],v['camera']):v for v in read(g.ROAD_CACHE/'manifest.json')['refs']}
    assert len(targets)==len(d.PAIRS)==13
    visible={}
    hidden=[]
    checked=[]
    for i,j in d.PAIRS:
        cam=d.CAM[j]
        stem=g.k.stem(i,cam)
        a=g.road.maps(trial.root,i,j,trial.info)
        if i in d.FOUR:
            v=obs[i,cam]
            op=OM/'renders'/(stem+'.npz')
            assert str(op)==v['npz'] and sha(op)==v['npz_sha256']
            checked.append(v['npz_sha256'])
            base=grids[i,j]['native']
            x,y=base['x'],base['y']
            with np.load(op,allow_pickle=False) as f:
                z=f['depth']
                alpha=f['opacity']
                assert z.shape==alpha.shape==(640,960) and np.isfinite(z).all() and np.isfinite(alpha).all()
                dz=np.stack([a['depth'][y,x],z[y,x]],axis=1)-base['z'][:,None]
                coverage=np.stack([a['alpha'][y,x],alpha[y,x]],axis=1)
                visible[i,j]=dict(base,a=coverage,dz=dz)
        path=g.ROAD_CACHE/(stem+'.npz')
        assert sha(path)==targets[i,cam]['sha']
        with np.load(path,allow_pickle=False) as f:
            mask,new,ref=f['core'],f['new'],f['z1']
        alpha,z=[g.road.cells([a],k,mask)[0] for k in ('delete_alpha','delete_z')]
        assert len(new)==mask.sum()==len(z)
        pred=(alpha*z).sum(-1)/np.maximum(alpha.sum(-1),1e-12)
        use=alpha.mean(-1)[new]>=.5
        hit=use&(abs(pred[new]-ref[new])<=.15+.025*ref[new])
        hidden.append(dict(raw=i,camera=cam,n=int(new.sum()),covered=int(use.sum()),good=int(hit.sum())))
    hits=np.stack(list(g.road.paired_flags(visible).values()))
    assert hits.shape==(890,2)
    cov=g.road.paired_flags({k:dict(v,dz=np.zeros_like(v['dz'])) for k,v in visible.items()})
    covered=np.stack(list(cov.values())).sum(0).tolist()
    totals={k:sum(x[k] for x in hidden) for k in ('n','covered','good')}
    assert totals['n']==33607
    if trial.tag=='Q10':
        assert totals['good']==21766
    return dict(visible=dict(n=890,covered=covered,good=hits.sum(0).tolist(),
                            trial_only=int((hits[:,0]&~hits[:,1]).sum()),omni_only=int((~hits[:,0]&hits[:,1]).sum())),
                deleted_a3_proxy=[totals,None],candidate_deleted_views=hidden,omni_depth_sha256=checked)


def run(root,write):
    import shutil
    assert subprocess.check_output(['findmnt','-n','-o','FSTYPE','/cloud/cloud-s3fs']).strip()==b'fuse.s3fs'
    assert shutil.disk_usage(HERE).free>10_000_000_000
    proof=evidence(root)
    print('verified',proof['tag'],proof['checkpoint'],file=sys.stderr,flush=True)
    tag=proof['tag']
    def part(name,exe):
        env=dict(os.environ)
        cmd=[exe,'-IB',str(Path(__file__).resolve()),str(root),'--part',name]
        text=subprocess.check_output(cmd,env=env)
        rec=json.loads(text.splitlines()[-1])
        assert rec['manifest']==proof['manifest'] and rec['part']==name and rec['script']==sha(Path(__file__))
        return rec['result']
    geo=part('geometry',CPU)
    print('geometry',tag,geo['all']['good'],geo['road']['visible'],file=sys.stderr,flush=True)
    scores=part('images',TORCH)
    assert proof['manifest']==sha(root/'manifest.json')
    record=dict(schema=1,status='PASS',order=[tag,'OmniRe-noSMPL-40K'],training_views=[480,597],
        fitted_on_117_evaluation_views=[False,True],evidence=proof,inputs={str(k):h for k,h in PINS.items()},
        script=sha(Path(__file__)),native=scores,geometry=geo,optimizer_updates=0,
        protocol=[
            'Physical three-camera RGB, raw 4 through 194 every fifth frame. Native PNGs only. Never read corrected RGB for quality.',
            '117 equal-weight images. Valid RGB PSNR, SSIM-Y on eroded 11x11 support, Alex v0.1 LPIPS with invalid pixels 128.',
            '377 matched crops on 15 identities. Minimum 128 valid physical vehicle-mask pixels at 480. 12 px context, minimum 96 px. Mean per car before equal averaging.',
            'Registration in the historical 832x480 comparison canvas. Count failures in all 48 units. Offset statistics use common successes only.',
            '6359 two-camera vehicle beams and 890 originally visible road beams. Both views require alpha >= 0.5 and absolute optical Z error <= 0.15 + 0.025 Z m.',
            'Only the trial has isolated actors and an a3 removal export. 33607 road cells use frozen projected training evidence, not a post-edit ground truth.',
            'OmniRe fitted all 597 views including these 117. Its native raw/198 object clock differs from S1. Use as a same-image fit reference only.',
            'OmniRe photo, crop, registration and vehicle depth data come from pinned records. Visible road resamples its original RGB+ED depth and opacity.',
            'The diagnostics verify the export, not the full training chain, convergence, or authorization to advance.'
        ])
    data=(json.dumps(record,allow_nan=False,separators=(',',':'))+'\n').encode()
    if write:
        dst=HERE/f'{tag}.json'
        if dst.exists():
            assert dst.read_bytes()==data,'Existing receipt differs. Preserve it.'
        else:
            with tempfile.NamedTemporaryFile(dir=HERE,delete=False) as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            os.replace(f.name,dst)
    print(json.dumps(dict(status='PASS',tag=tag,checkpoint=proof['checkpoint'],whole=scores['whole']['all'],
        actor_equal_lpips=scores['actor_equal_lpips'],registration=geo['all']['success'],depth=geo['all']['good'],
        road=geo['road']['visible']['good'],deleted=geo['road']['deleted_a3_proxy'],bytes=len(data),saved=write)))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path,nargs='?')
    p.add_argument('--fixture',choices=['Z25','Q10'])
    p.add_argument('--write',action='store_true')
    p.add_argument('--part',choices=['geometry','images'],help=argparse.SUPPRESS)
    a=p.parse_args()
    if (a.root is None)==(a.fixture is None):
        p.error('use a score path or --fixture Z25 or --fixture Q10')
    root=a.root.absolute() if a.root else {'Z25':Z25,'Q10':Q10}[a.fixture]
    assert len(os.sched_getaffinity(0))==1 and not os.environ['CUDA_VISIBLE_DEVICES']
    assert all(sha(k)==v for k,v in PINS.items()),'scorer or reference changed'
    if a.part:
        assert not a.write and root.resolve()==root and root.is_relative_to(W)
        pin=sha(root/'manifest.json')
        trial=Trial(root,'Z25' if root==Z25 else root.name)
        func=geometry if a.part=='geometry' else image_scores
        output=func(trial)
        assert not os.environ['CUDA_VISIBLE_DEVICES'] and pin==sha(root/'manifest.json')
        print(json.dumps(dict(manifest=pin,part=a.part,result=output,script=sha(Path(__file__))),allow_nan=False,separators=(',',':')))
    else:
        run(root,a.write)
if __name__=='__main__':
    main()

