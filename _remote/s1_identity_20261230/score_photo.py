#!/root/autodl-tmp/envs/drivingeditor/bin/python -IB
"""CPU physical renders, measured on the same frozen physical regions for every model."""
from pathlib import Path
import argparse,os,sys,hashlib,shutil,json,time,resource
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'s1_vehicle_full_20261230'
sys.path.insert(0,str(OLD))
import full_eval as e
np,cv2=e.np,e.cv2
cv2.ocl.setUseOpenCL(False)
N=e.W/HERE.name
OUT=N/'score'
MASK=N/'masks'
SRC=Path(__file__).resolve()
SCORER='f5a9cf2fc0ac5051edfa0747f3befe72fa954fe1efc2e3de67ea949ff02d66bf'
MASKS='10fa909631690d5eaba4901b0c86699609658d2798c24d02c4a659b69e0a8a8e'
assert e.sha(e.SRC)==SCORER and e.SRC==OLD/'full_eval.py'
PINS={'F10':'89012aab53cbf4dbb9f8356613349224b9c7c0acb5fdc84b22cd1d529a410665',
      'U10':'cdeae2acd1669e0a7b7e02f782c03bec1c4e4194f0f179b2a711ab1721aff896',
      'Omni40':'7213874cc43c930b84c6bbda852c00c545d61d8143cb4ab6fa6c758211fdd78c'}
MODELS=tuple(PINS)+('I10',)
TEST=[(79,e.CAMS[0]),(79,e.CAMS[2]),(145,e.CAMS[1]),(198,e.CAMS[0])]
FIELDS=['psnr','ssim_y','lpips']
REGIONS=['target','context','core']
MEASURES=[r+'_'+k for r in REGIONS for k in FIELDS]
PROTO=[
 'Rectified native 960x640 fixed RGB. Unchanged whole-view metrics on optical support.',
 'Physical owner on valid 480x320 grid, 2x nearest expansion intersected with native optical validity. No semantic re-filtering. 255 ignored.',
 'Context is the unchanged valid bounding crop with 12 px padding, minimum side 96. Includes neighboring objects and background.',
 'Target uses only identity pixels. Core uses 5x5 identity erosion on the 480 grid, minimum 8 core pixels. Both regions use the same crop as context.',
 'Target/core PSNR and SSIM-Y averaged at region centers. Outside each region both RGB images are neutral gray 128 for SSIM and LPIPS Alex v0.1. Whole-view and context SSIM use 11x11 optical support.',
 'Each region is paired by raw, camera and owner. Vehicle summary equally weights actors after averaging eligible observations with at least 128 physical pixels. Tiny views and a18 reported separately.',
 'Historical 117 and 480 are diagnostic partitions. F10, I10 and Omni40 trained on 597 images. U10 trained on 480 images.']
CORE_FILE=HERE.parent/'s1_mask_roster_20261230/train_labels.py'
CORE_SHA='b503759b04eadab5aa79fba38ff75ec28f8f7ab741ad7cf85e388984d92032b9'
def physical_core(ids,actors):
    # Isolate the pinned CPU function from the separate raw-record reader.
    if not hasattr(physical_core,'measure'):
        assert e.sha(CORE_FILE)==CORE_SHA
        src=CORE_FILE.read_text()
        coverage=np.zeros(256,bool);coverage[actors]=True
        g=dict(np=np,cv2=cv2,K5=np.ones((5,5),np.uint8),coverage=coverage)
        exec(src[src.index('def positive_core('):src.index('def verified_inputs(')],g)
        physical_core.measure=g['positive_core']
    return physical_core.measure(ids)
def resources():
    free=min(shutil.disk_usage(p).free for p in ('/',N))
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    assert free>10_200_000_000 and rss<2_000_000_000,(free,rss)
    return free,rss
def write(name,data):
    resources()
    OUT.mkdir(exist_ok=True)
    dest=OUT/name
    assert dest.resolve()==dest and dest.parent==OUT and dest.suffix=='.json'
    tmp=dest.with_suffix('.part')
    assert not tmp.is_symlink()
    tmp.write_text(json.dumps(data,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
    tmp.replace(dest)
    return e.sha(dest)
def check_inputs():
    assert e.sha(MASK/'manifest.json')==MASKS,'physical mask set changed'
    doc=e.read(MASK/'manifest.json')
    index={(v['raw'],v['camera']):v for v in doc['rows']}
    assert len(index)==len(doc['rows'])==597 and set(index)==set(e.ALL)
    scene=e.scene()
    assert doc['actors']==scene['actors']
    for (i,c),v in index.items():
        assert e.CAMS[v['index']]==c and v['file']==f'{i:03}_{e.CAMS.index(c)}.npz'
    scene['index']=index
    return scene
def source(tag,scene):
    # Baselines bind the prior complete checkpoint validation through pinned
    # receipts. No need to reopen multi-GB optimizer states for each comparison.
    if tag=='I10':
        root=N/'F10'
        manifest=e.read(root/'manifest.json')
        assert manifest['step']==10000 and manifest['training_views']==597
        assert Path(manifest['checkpoint_path']).resolve().is_relative_to(N)
        root,keys,files,proof=e.source(root,scene)
        assert keys==e.ALL
        return root,files,proof,{}
    root=e.WORK/tag
    prev=e.OUT/f'{tag}_597.json'
    assert e.sha(prev)==PINS[tag]
    old=e.read(prev)
    m=e.read(root/'manifest.json')
    proof=old['evidence']
    assert m['status']==old['status']=='PASS' and old['script']==SCORER and old['available']==597
    assert e.sha(root/'manifest.json')==proof['source_manifest'] and m['checkpoint']==proof['checkpoint']
    assert m['views']==597 and m['step']==(40000 if tag=='Omni40' else 10000)
    assert m['training_views']==(480 if tag=='U10' else 597) and m['resolution']==[960,640]
    e.validate_rows(m,e.ALL,scene)
    oldviews={(v['raw'],v['camera']):v for v in old['images']}
    assert set(oldviews)==set(e.ALL)
    return root,m['files'],proof,oldviews
def regions(scene,key):
    row=scene['index'][key];p=MASK/row['file']
    assert e.sha(p)==row['sha256']
    with np.load(p,allow_pickle=False) as z:ids=z['physical']
    valid=scene['valid'][key[1]]
    assert ids.dtype==np.uint8 and ids.shape==(320,480) and np.isin(ids,[0,255]+scene['actors']).all()
    low=valid[::2,::2]
    core_ids=physical_core(ids,scene['actors'])
    for a in scene['actors']:
        obj=(ids==a)&low
        y,x=np.nonzero(obj)
        if not len(x):continue
        x0,x1=e.box(np.r_[x*2,x*2+1],960);y0,y1=e.box(np.r_[y*2,y*2+1],640)
        cut=np.s_[y0:y1,x0:x1]
        def native(mask):return mask.repeat(2,0).repeat(2,1)[cut]&valid[cut]
        body=native(obj)
        core=(core_ids==a)&low
        data=dict(raw=key[0],camera=key[1],actor=f'a{a-1}',pixels_480=len(x),core_480=int(core.sum()),
                  pixels=int(body.sum()),xyxy=[x0,y0,x1,y1],region_hash=e.digest(body.tobytes()+native(core).tobytes()))
        assert body.any()
        yield data,cut,body,native(core) if data['core_480']>=8 else None
def evaluation(row,gt,pred,valid,body,core,net,photo):
    for name,mask in zip(REGIONS,[body,None,core]):
        if mask is None and name=='core':
            row.update({name+'_'+k:None for k in FIELDS});continue
        if mask is None:
            vals=e.metrics(gt,pred,valid,net,photo)
        else:
            left=gt.copy();right=pred.copy()
            left[~mask]=128;right[~mask]=128
            vals=e.metrics(left,right,valid,net,photo,mask)
        for k in FIELDS:row[name+'_'+k]=vals[k]
    return row
def evaluate(tag,scene,net,photo,test):
    root,files,proof,previous=source(tag,scene)
    selected=TEST if test else e.ALL
    images=[];objects=[];support=hashlib.sha256();clock=time.monotonic()
    for idx,key in enumerate(selected,1):
        i,c=key
        fn=e.filename(key);item=files[fn]
        pred=e.image(root/fn,item['native'],pixels=item.get('rgb'))
        gt=e.gt_at(scene,key);valid=scene['valid'][c]
        score=e.metrics(gt,pred,valid,net,photo)
        if previous:
            for k in FIELDS:assert abs(score[k]-previous[key][k])<2.e-5,(tag,key,k)
        images.append(dict(raw=i,camera=c,**score))
        support.update(scene['index'][key]['sha256'].encode())
        for row,cut,body,core in regions(scene,key):
            support.update(json.dumps(row,sort_keys=True).encode())
            objects.append(evaluation(row,gt[cut],pred[cut],valid[cut],body,core,net,photo))
        if idx%30==0:print(tag,idx,len(objects),round(time.monotonic()-clock,1),resources(),flush=True)
    assert e.sha(root/'manifest.json')==proof['source_manifest'] and not photo.torch.cuda.is_initialized()
    assert e.sha(MASK/'manifest.json')==MASKS and objects
    result=dict(status='TEST' if test else 'PASS',model=tag,views=len(images),actors=[f'a{a-1}' for a in scene['actors']],
            images=images,objects=objects,protocol=PROTO,script=e.sha(SRC),metrics_code=SCORER,weights=photo.vis.WEIGHTS,
            core_sha=CORE_SHA,old_receipt=PINS.get(tag),evidence=proof,mask_manifest=MASKS,support=support.hexdigest())
    if not test:
        assert len(images)==597 and {r['actor'] for r in objects}==set(result['actors'])
        write(tag+'.json',result)
    print(tag,result['status'],len(images),len(objects),e.avg(images),support.hexdigest(),resources(),flush=True)
    return result
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('models',choices=MODELS,nargs='+')
    ap.add_argument('--test',action='store_true')
    args=ap.parse_args()
    print('start',resources(),flush=True)
    scene=check_inputs()
    sys.path.insert(0,str(e.H/'init_eval'))
    import photo
    assert Path(photo.__file__)==e.H/'init_eval/photo.py'
    assert photo.torch.get_num_threads()==photo.torch.get_num_interop_threads()==cv2.getNumThreads()==1
    net=photo.vis.network()
    result=[]
    with photo.torch.no_grad():
        for tag in args.models:result.append(evaluate(tag,scene,net,photo,args.test))
    assert len(set(r['support'] for r in result))==1
    if args.test:
        write('test.json',dict(scope='Small CPU path only',runs=result))
if __name__=='__main__':main()

