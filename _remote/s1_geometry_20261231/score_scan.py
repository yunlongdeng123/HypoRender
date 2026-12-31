#!/root/autodl-tmp/envs/drivingeditor/bin/python -IB
"""Scene065 paired scoring. One low-priority CPU, no optimization or rendering.

  /root/autodl-tmp/envs/drivingeditor/bin/python -IBu score_scan.py --test
  /root/autodl-tmp/envs/drivingeditor/bin/python -IBu score_scan.py
  /root/autodl-tmp/envs/drivingeditor/bin/python -IBu score_scan.py --verify

10-time blocks resume only with identical input and scorer hashes. Raw scores
stay in the job tree. Test runs replay I10 and cannot satisfy production checks.
"""
import argparse,hashlib,io,json,math,os,sys,time
from pathlib import Path
from collections import defaultdict
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'s1_identity_20261230'
ROB=HERE.parent/'s1_robust_20261230'
BASE=HERE.parent/'s1_vehicle_full_20261230'
sys.path[:0]=[str(OLD),str(ROB),str(BASE)]
sys.dont_write_bytecode=True
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
os.nice(19-os.nice(0))
os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
import score_photo as photo
import score_uncertainty as stats
import background_review as bg
import cross_view as cv
import common
from score_photo import e,np,cv2
from PIL import Image
SRC=Path(__file__).resolve()
ROOT=e.W/'s1_geometry_20261231'
TEST_RAWS=[45,59,79,154,198]
FROZEN=common.TAGS
CAMS=e.CAMS
SEED=stats.SEED
GRID='legacy_832'
GRIDS=(GRID,'native_centers_832')
REFS={
    OLD/'score_photo.py':'be31fc4cbdfa191da0abce16d475b347d377d5c2c028a96a5d6902b6597d372f',
    OLD/'score_compare.py':'05a9c0062ff93108f9a85149fe71c3ee75d4776fab191a9847bb8ff6063870c0',
    OLD/'score_uncertainty.py':'ef6778de1141ad6e478c129914211381f2dada5c0619512043a41fa94f1f68a0',
    OLD/'background_review.py':'8d32b18aec2e8af2002de51b78f87f476119755d4370f139c07917a16a0d37f9',
    ROB/'common.py':'e5ab828c324a205d3b96c62d7672fd1fd4b49cc36cb24ed609c992d460ed0362',
    ROB/'common.json':'60ca2b4ea01f9f4d9b9a407aebdc215694c724f0e81e976b4c3d82caef64a65c',
    ROB/'cross_view.py':'669ea068f600320053d81cc3e9cfaf7f0077f6282f9b3d130ef4eb46ee13e0f5',
    ROB/'illustrations.json':'be0c3d1bea5daab0254e8a3feeb74c7f32a8c122c5859109e4cc60e21adb7c8f',
    cv.Q/'cross_view_raw.json':'903c3cd592fc7655bcc81e1136a0a643d42e15b35970d493d93d27a11760a698',
    Path(cv.a.__file__):'44a2b7a1a637c0ea8b0556aea53e609e90a0ffc085b33e7890f9fbf001defc65',
    cv.M/'index.json':'f96e8ad24707aa235c7d98c477b20a4c50347eae0b0ba2aaf52e27f800e7d4eb',
    photo.N/'runtime/views.json':'0e2a66bc58ad30392859f0da6a1a293a867e43231df8ef76fca149ff67ffeaf0',
    bg.PANEL:'7faaf5a45d7588850158b9ecd6e4552f4e8fd2a9cc3c40fc65b354a6c73d8979',
    photo.MASK/'manifest.json':photo.MASKS,photo.CORE_FILE:photo.CORE_SHA,e.SRC:photo.SCORER}
assert __debug__ and not os.environ['CUDA_VISIBLE_DEVICES'] and cv2.getNumThreads()==1
assert [Path(m.__file__) for m in (photo,stats,common,cv,e)]==[
    OLD/'score_photo.py',OLD/'score_uncertainty.py',ROB/'common.py',ROB/'cross_view.py',BASE/'full_eval.py']

def args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--test',action='store_true',help='Only a small I10 self-replay and protocol checks')
    p.add_argument('--verify',action='store_true',help='Read-only raw image and result integrity check')
    return p.parse_args()
def write(ctx,path,doc):
    out=ctx['out']
    assert path.resolve()==path and (path.parent==out or (ctx['test'] and path==HERE/'score_test.json'))
    data=(json.dumps(doc,ensure_ascii=False,allow_nan=False,separators=(',',':'),sort_keys=True)+'\n').encode()
    if path.name in ('summary.json','score_test.json'):assert len(data)<500000
    if ctx['verify']:
        assert path.read_bytes()==data,('verification failed',path)
    else:
        photo.resources()
        tmp=out/(path.name+'.partial')
        assert not tmp.is_symlink()
        tmp.write_bytes(data)
        # Overlayfs st_dev may differ for regular files and their own directory.
        tmp.replace(path)
    return e.digest(data)
def bindings(tag,manifest,baselines):
    assert manifest['status']=='PASS' and manifest['views']==manifest['training_views']==597
    assert manifest['step']==10000 and manifest['training_split']=='all_597'
    assert manifest['physical'] is True and manifest['legacy_front'] is False
    assert not manifest['calibrated'] and not manifest['corrected'] and manifest['optimizer_updates']==0
    assert manifest['resolution']==[960,640] and manifest['cameras']==list(CAMS)
    assert manifest['views_sha']==REFS[photo.N/'runtime/views.json']
    assert e.sha(manifest['views_path'])==manifest['views_sha']
    if tag=='I10_REPLAY':
        assert manifest['checkpoint']==baselines['I10']['evidence']['checkpoint']
    else:
        assert tag=='G10' and manifest['tag'] in ('F10','G10')
        assert Path(manifest['checkpoint_path']).resolve().is_relative_to(ROOT)
        assert manifest['checkpoint'] not in {r['evidence']['checkpoint'] for r in baselines.values()}
def anchors():
    keys={(r['raw'],r['camera'],r['actor']) for r in e.read(bg.PANEL)['rows']}
    keys.update((r['raw'],CAMS[r['camera']],f"a{r['actor']}") for r in e.read(ROB/'illustrations.json')['rows'])
    return sorted(keys)
def context(opt):
    photo.resources()
    for path,h in REFS.items():assert e.sha(path)==h,path
    scene=photo.check_inputs()
    historical,files=stats.inputs(FROZEN)
    assert files==common.SCORES
    protocol=e.read(ROB/'common.json')
    raw=e.read(cv.Q/'cross_view_raw.json')
    assert raw['script']==REFS[ROB/'cross_view.py'] and raw['beams']==REFS[cv.M/'index.json']
    assert historical['I10']['support']==protocol['support']
    dirs={'F10':e.WORK/'F10','I10':photo.N/'F10','Omni40':e.WORK/'Omni40'}
    sources={};pins={}
    for label,root in dirs.items():
        digest=pins[label]=e.sha(root/'manifest.json')
        assert digest==historical[label]['evidence']['source_manifest']==raw['inputs'][label]
        manifest=e.read(root/'manifest.json')
        e.validate_rows(manifest,e.ALL,scene)
        sources[label]=(root,manifest['files'])
    test=opt.test
    tag='I10_REPLAY' if test else 'G10'
    render=(photo.N if test else ROOT)/'F10'
    mp=render/'manifest.json'
    manifest=e.read(mp)
    bindings(tag,manifest,historical)
    e.validate_rows(manifest,e.ALL,scene)
    if not test:
        # Covers all camera hashes and declaration checks, views, checkpoint,
        # file size and optimizer step metadata. The checkpoint stays remote.
        root,keys,files_new,proof=e.source(render,scene)
        assert root==render and keys==e.ALL and proof['checkpoint']==manifest['checkpoint']
        assert e.sha(mp)==proof['source_manifest']
        for label,(base,imgs) in sources.items():
            assert any(files_new[n]['rgb']!=imgs[n]['rgb'] for n in files_new),('baseline replay',label)
    pins[tag]=e.sha(mp)
    sources[tag]=(render,manifest['files'])
    out=ROOT/('score_test' if test else 'score')
    if not opt.verify:out.mkdir(parents=True,exist_ok=True)
    assert out.resolve()==out and out.is_dir()
    common14=protocol['mapping']['common'];main=[t for t in historical['I10']['actors'] if t!='a18']
    assert common14==[f'a{t}' for t in cv.COMMON] and len(main)==15 and set(main)-set(common14)=={'a13'}
    contract=dict(status='TEST_I10_REPLAY' if test else 'G10_10K',model=tag,manifests=pins,
        checkpoint=manifest['checkpoint'],support=historical['I10']['support'],scores=files,source=e.sha(SRC),
        fixed={str(k):h for k,h in REFS.items()},grid_offset=[-832/1920,-555/1280],
        raws=TEST_RAWS if test else list(range(199)))
    identity=e.digest(json.dumps(contract,sort_keys=True,separators=(',',':')).encode())
    refs=defaultdict(list)
    for j,r in enumerate(historical['I10']['objects']):refs[r['raw'],r['camera']].append((j,r))
    data={(r['raw'],r['pair'],r['actor']):r for r in raw['rows']}
    assert len(data)==len(raw['rows'])==606
    return dict(out=out,verify=opt.verify,test=test,tag=tag,contract=contract,id=identity,scene=scene,
             historical=historical,refs=refs,data=data,motion=e.read(cv.M/'index.json')['rows'],
             common14=common14,main15=main,sources=sources,protocol=protocol,anchors=anchors())
def registration(ctx,i,data):
    path=cv.M/f'{i:03}.npz';row=ctx['motion'][i]
    assert row['raw']==i and e.sha(path)==row['sha256']
    recorded=[]
    with np.load(path,allow_pickle=False) as z:
        for k,pair in ((1,'LF'),(2,'FR')):
            raw=z[pair]
            for owner in np.unique(raw[:,4].astype(int)):
                actor=f'a{owner-1}' if owner else 'static'
                if owner and actor not in ctx['common14']:continue
                q=raw[raw[:,4]==owner]
                pts=q[cv.a.valid(q[:,:2])&cv.a.valid(q[:,2:4])]
                if len(pts)<30:continue
                old=ctx['data'][i,pair,actor]
                assert len(pts)==old['beams'] and len(np.unique(pts[:,6]))==len(pts)
                r=dict(raw=i,pair=pair,actor=actor,beams=len(pts),beam_sha=e.digest(pts[:,6].tobytes()))
                for mode in GRIDS:
                    delta=np.asarray(ctx['contract']['grid_offset']) if mode!=GRID else np.zeros(2)
                    x,y=[(pts[:,j:j+2]+delta).astype('f') for j in (0,2)]
                    r[mode]={}
                    for tag in data[0]:
                        if mode==GRID and tag!=ctx['tag'] and not ctx['test']:
                            u=old['match'][tag]
                        else:
                            u=cv.calc(cv.a.patches(data[0][tag],x),cv.a.patches(data[k][tag],y))
                            if mode==GRID and ctx['test']:
                                ref=old['match']['I10' if tag==ctx['tag'] else tag]
                                assert ref['ok']==u['ok'] and (not u['ok'] or abs(ref['px']-u['px'])<=1.e-5)
                        r[mode][tag]=[u['ok'],u['px']]
                recorded.append(r)
    return recorded
def background(scene,key,images):
    i,c=key;entry=scene['index'][key]
    p=photo.MASK/entry['file']
    assert e.sha(p)==entry['sha256']
    with np.load(p,allow_pickle=False) as f:ids=f['physical']
    valid=scene['valid'][c]
    outside=(ids==0)|(ids==255)
    near=cv2.distanceTransform(outside.astype('u1'),cv2.DIST_L2,5)<=6
    grid=bg.up((ids==255)*2+near)
    grid[(bg.up(outside)==0)|~valid]=4
    vec=grid.ravel()
    sizes=np.bincount(vec,minlength=5)[:4]
    # Column order: static far, static near, unknown far, unknown near.
    result={'pixels':sizes.tolist()}
    for tag,pred in images.items():
        if tag=='real':continue
        sq,_,gray,_=bg.error(images['real'],pred)
        result[tag]=dict(sse=np.bincount(vec,sq.ravel(),minlength=5)[:4].astype('i8').tolist(),
            gray=np.bincount(vec,gray.ravel(),minlength=5)[:4].astype('i8').tolist())
    return grid,result
def box_bg(images,grid,cut):
    ok=grid[cut]!=4
    result={'pixels':int(ok.sum())}
    for label,im in images.items():
        if label=='real':continue
        # Evaluate texture on the original frame before restricting to a crop.
        sq,_,mask,_=bg.error(images['real'],im)
        result[label]=[int(sq[cut][ok].sum(dtype='d')),int(mask[cut][ok].sum())]
    return result
def same_scores(x,y,fields):
    for f in fields:
        if y[f] is None:assert x[f] is None
        else:assert math.isfinite(x[f]) and abs(x[f]-y[f])<2e-5,(f,x[f],y[f])
def metadata(r):
    return {k:v for k,v in r.items() if k not in photo.MEASURES}
def capture(ctx,raws,net,ph):
    scene=ctx['scene'];tag=ctx['tag']
    d=dict(fingerprint=ctx['id'],raws=raws,frames=[],objects=[],registration=[])
    for i in raws:
        data={}
        for j,c in enumerate(CAMS):
            key=(i,c)
            images=cv.frame(scene,ctx['sources'],key)
            gt,pred=images['real'],images[tag]
            valid=scene['valid'][c]
            grid,back=background(scene,key,images)
            score=e.metrics(gt,pred,valid,net,ph)
            if ctx['test']:same_scores(score,ctx['historical']['I10']['images'][i*3+j],photo.FIELDS)
            d['frames'].append(dict(raw=i,camera=c,gt_rgb=e.digest(gt.tobytes()),background=back,**score))
            refs=ctx['refs'][key]
            observations=list(photo.regions(scene,key))
            assert len(refs)==len(observations)
            for (k,expected),(row,cut,body,core) in zip(refs,observations):
                assert metadata(expected)==row,(key,expected['actor'])
                values=photo.evaluation(row,gt[cut],pred[cut],valid[cut],body,core,net,ph)
                if ctx['test']:same_scores(values,expected,photo.MEASURES)
                record={'index':k,'scores':values}
                if (*key,values['actor']) in ctx['anchors']:record['outside']=box_bg(images,grid,cut)
                d['objects'].append(record)
            data[j]={name:cv.a.gray(np.asarray(Image.fromarray(im).resize((832,555),
                Image.Resampling.BILINEAR).crop((0,38,832,518)))[:,:,::-1].copy()) for name,im in images.items()}
        d['registration'].extend(registration(ctx,i,data))
    return d
def groups(ctx):
    raws=ctx['contract']['raws']
    return [(ctx['out']/f'block_{r[0]:03}_{r[-1]:03}.json',r)
            for r in [raws[i:i+10] for i in range(0,len(raws),10)]]
def seal(doc):
    return e.digest(json.dumps(doc,sort_keys=True,separators=(',',':'),allow_nan=False).encode())
def read_block(ctx,path,raws):
    doc=e.read(path)
    assert doc.pop('sha256')==seal(doc) and doc['fingerprint']==ctx['id'] and doc['raws']==raws
    assert [(x['raw'],x['camera']) for x in doc['frames']]==[(i,c) for i in raws for c in CAMS]
    assert [r['index'] for r in doc['objects']]==[j for i in raws for c in CAMS for j,_ in ctx['refs'][i,c]]
    for r in doc['objects']:
        ref=ctx['historical']['I10']['objects'][r['index']]
        assert metadata(r['scores'])==metadata(ref)
        if ctx['test']:same_scores(r['scores'],ref,photo.MEASURES)
    expected={(i,p,a) for i,p,a in ctx['data'] if i in raws}
    assert len(doc['registration'])==len(expected)
    assert {(r['raw'],r['pair'],r['actor']) for r in doc['registration']}==expected
    return doc
def verify_frames(ctx,doc):
    for x in doc['frames']:
        key=(x['raw'],x['camera'])
        assert e.digest(e.gt_at(ctx['scene'],key).tobytes())==x['gt_rgb']
        entry=ctx['scene']['index'][key]
        assert e.sha(photo.MASK/entry['file'])==entry['sha256']
        fn=e.filename(key)
        for path,files in ctx['sources'].values():assert e.sha(path/fn)==files[fn]['native']
    for i in doc['raws']:assert e.sha(cv.M/f'{i:03}.npz')==ctx['motion'][i]['sha256']
def run():
    ctx=context(args())
    print('SCORING',ctx['contract']['status'],ctx['id'],photo.resources(),flush=True)
    start=time.monotonic()
    net=None
    for path,raws in groups(ctx):
        if (ctx['test'] or not path.is_file()) and not ctx['verify']:
            if net is None:
                sys.path.insert(0,str(e.H/'init_eval'))
                import photo as ph
                assert Path(ph.__file__)==e.H/'init_eval/photo.py' and ph.vis.WEIGHTS==ctx['historical']['I10']['weights']
                assert ph.torch.get_num_threads()==ph.torch.get_num_interop_threads()==1
                net=ph.vis.network()
            with ph.torch.no_grad():doc=capture(ctx,raws,net,ph)
            assert not ph.torch.cuda.is_initialized()
            doc['sha256']=seal(doc)
            write(ctx,path,doc)
        else:verify_frames(ctx,read_block(ctx,path,raws))
        print(path.name,round(time.monotonic()-start,1),photo.resources(),flush=True)
    # Load only the local comparator after resolving the pinned historical modules.
    sys.path.append(str(HERE))
    import compare_scan
    assert Path(compare_scan.__file__)==HERE/'compare_scan.py'
    compare_scan.finish(ctx)
if __name__=='__main__':
    sys.modules.setdefault('score_scan',sys.modules[__name__])
    run()

