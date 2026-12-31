"""CPU only, pinned LPIPS v0.1 AlexNet. Exact map sums and an independent source split.
Use drivingeditor/bin/python -IBu attribution_maps.py. A second --verify pass does not write.
"""
from pathlib import Path
import sys,os,argparse,json,time,shutil,resource
SRC=Path(__file__).resolve()
HERE=SRC.parent
sys.path.insert(0,str(HERE))
import score_scan as sc
from score_scan import photo,e,np,cv2
ROOT=sc.ROOT
OLD=ROOT.parent/'s1_scan_20261230'
OUT=ROOT/'attribution'
TAGS=('G10','S10','Omni40')
CAMS=e.CAMS
PIN={'G10':'61807ca92086d523928c1e0e030141657b50b6b22a3bdbf2bac0e1d3d4714b7f',
     'S10':'7948b7750384478d5e93a6a3a32ae4eee1e97ee28494d00c114ffbdeaae8d652',
     'Omni40':sc.common.SCORES['Omni40']}
def resources():
    free,rss=photo.resources()
    assert min(free,shutil.disk_usage(OUT).free)>10_200_000_000
    return free,rss
def save(p,obj,verify):
    raw=(json.dumps(obj,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode()
    assert p.resolve()==p and p.parent==OUT
    if verify:assert p.read_bytes()==raw,p
    else:
        resources()
        tmp=p.with_suffix('.part')
        assert not tmp.is_symlink()
        tmp.write_bytes(raw);tmp.replace(p)
    return e.digest(raw)
def data():
    scene=photo.check_inputs()
    prior=photo.OUT/'Omni40.json'
    assert e.sha(prior)==PIN['Omni40']
    omni=e.read(prior)
    assert e.sha(photo.SRC)==sc.REFS[photo.SRC]
    roster=e.read(sc.ROB/'common.json')['mapping']['common']
    assert len(roster)==14
    rows={'Omni40':omni['objects']}
    manifests={'Omni40':omni['evidence']['source_manifest']}
    expected={}
    for tag,folder in [('G10',ROOT),('S10',OLD)]:
        base=folder/'score'
        assert e.sha(base/'summary.json')==PIN[tag]
        d=e.read(base/'summary.json');prov=d['provenance']
        assert d['model']==tag and d['protocol']['common14']==roster
        assert prov['contract']['support']==omni['support']
        assert prov['contract']['manifests']['Omni40']==manifests['Omni40']
        manifests[tag]=prov['contract']['manifests'][tag]
        expected[tag]=d['models'][tag]['common14']['actors_equal']['target_lpips']
        expected['Omni40']=d['models']['Omni40']['common14']['actors_equal']['target_lpips']
        rows[tag]=[]
        for name,h in sorted(prov['blocks'].items()):
            if name=='prior_summary':
                assert h==PIN['S10'] and tag=='G10'
                continue
            path=base/name;assert e.sha(path)==h
            b=e.read(path)
            assert b.pop('sha256')==sc.seal(b) and b['fingerprint']==prov['fingerprint']
            for record in b['objects']:
                assert record['index']==len(rows[tag])
                rows[tag].append(record['scores'])
    sources={}
    for tag,folder in [('G10',ROOT/'F10'),('S10',OLD/'F10'),('Omni40',e.WORK/'Omni40')]:
        p=folder/'manifest.json'
        assert e.sha(p)==manifests[tag]
        manifest=e.read(p)
        e.validate_rows(manifest,e.ALL,scene)
        sources[tag]=(folder,manifest['files'])
    assert all(len(r)==2517 for r in rows.values())
    refs={};total=0
    for k,r in enumerate(rows['G10']):
        meta=sc.metadata(r)
        assert all(sc.metadata(rows[t][k])==meta for t in TAGS)
        if r['pixels_480']>=128 and r['actor'] in roster:
            refs.setdefault((r['raw'],r['camera']),{})[r['actor']]=(meta,[rows[t][k]['target_lpips'] for t in TAGS])
            total+=1
    assert total==2079
    return scene,sources,refs,dict(inputs=PIN,manifests=manifests,target=expected,roster=roster,weights=omni['weights'],
          masks=photo.MASKS,support=omni['support'],scorer=e.sha(photo.SRC),script=e.sha(SRC))
def fractions(mask,shape):
    # Exact intersection in a regular feature lattice projected over the
    # unchanged crop domain. Areas in a feature cell always sum to one.
    h,w=shape
    a=cv2.resize(mask.astype('d'),(w,h),interpolation=cv2.INTER_AREA)
    assert abs(float(mask.mean()-a.mean()))<1.e-6
    return a.clip(0,1)
def regional(maps,core,body):
    regions=[];single=[];parts=[]
    for a in maps:
        a=a.astype('d')
        h,w=a.shape
        t=fractions(body,a.shape)
        c=np.minimum(fractions(core,a.shape),t)
        f=np.stack([c,t-c,1-t])
        assert f.min()>=0 and np.max(np.abs(f.sum(0)-1))<1.e-12
        regions.append((f*a).mean((1,2)))
        # Sensitivity: use nearest actual AlexNet receptive-field centre
        # rather than overlap on a crop-scaled grid.
        stride=(4,8,16,16,16)[len(single)]
        centre=(3,7,15,15,15)[len(single)]
        yi=centre+np.arange(h)*stride;xi=centre+np.arange(w)*stride
        assert yi[-1]<body.shape[0] and xi[-1]<body.shape[1]
        c0=core[np.ix_(yi,xi)];t0=body[np.ix_(yi,xi)]
        f0=np.stack([c0,t0&~c0,~t0])
        single.append((f0*a).mean((1,2)))
        parts.append(float(a.mean()))
    return np.stack(regions),np.stack(single),np.array(parts)
def run_one(net,ph,features,images,valid,core,body):
    assert not (core&~body).any() and not (body&~valid).any()
    masked=[x.copy() for x in images]
    for x in masked:x[~body]=128
    assert all(np.all(x[~body]==128) for x in masked)
    vals=[];spatial=[];centre=[];sources=[];layers=[]
    for im in masked[1:]:
        features.clear()
        lp,=ph.lp(net,[masked[0],im],valid)
        assert len(features)==5
        area,nearest,dist=regional([y[0] for y in features],core,body)
        assert abs(area.sum()-lp)<2.e-6 and abs(nearest.sum()-lp)<2.e-6
        vals.append(lp);spatial.append(area);centre.append(nearest);layers.append(dist)
    # Source attribution, not a re-masking of LPIPS features. The usual target
    # score is the two-player game with core and inner edge prediction errors.
    # Restore each subset to GT in turn and divide the interaction equally.
    mixed=[]
    for im in masked[1:]:
        a=im.copy();a[~core]=masked[0][~core]
        b=im.copy();b[core]=masked[0][core]
        mixed.extend([a,b])
    features.clear()
    swap=np.asarray(ph.lp(net,[masked[0],*mixed],valid)).reshape(3,2)
    alone=np.stack([a.astype('d').mean((1,2)) for a in features],-1).reshape(3,2,5)
    assert np.max(np.abs(alone.sum(2)-swap))<2.e-6
    for j,(p,a) in enumerate(zip(layers,alone)):
        sources.append(a+(p-a.sum(0))[None,:]/2.)
    item=dict(score=vals,region=np.stack(spatial).tolist(),centre=np.stack(centre).tolist(),
        source=np.stack(sources).tolist(),only=swap.tolist())
    for name in ('region','centre','source'):
        assert np.max(np.abs(np.asarray(item[name]).sum((1,2))-vals))<2.e-6
    return item
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    ap.add_argument('--test',action='store_true')
    opt=ap.parse_args()
    if not opt.verify:OUT.mkdir(exist_ok=True)
    print('SPACE',resources(),flush=True)
    scene,sources,refs,header=data()
    sys.path.insert(0,str(e.H/'init_eval'))
    import photo as ph
    assert Path(ph.__file__)==e.H/'init_eval/photo.py' and ph.vis.WEIGHTS==header['weights']
    assert ph.torch.get_num_threads()==ph.torch.get_num_interop_threads()==1
    net=ph.vis.network()
    assert net.pnet_type=='alex' and len(net.lins)==5 and net.version=='0.1' and not net.spatial
    features=[]
    def record(module,inputs,output):
        assert module is net.lins[len(features)] and output.shape[1]==1
        features.append(output[:,0].detach().cpu().numpy())
    handles=[m.register_forward_hook(record) for m in net.lins]
    print('LOADED',resources(),flush=True)
    start=time.monotonic();counts={};proof={}
    with ph.torch.no_grad():
        for c in (CAMS[1],CAMS[2],CAMS[0]):
            records=[]
            for i in range(199):
                key=(i,c)
                if key not in refs:continue
                frames=sc.cv.frame(scene,sources,key)
                valid=scene['valid'][c]
                for meta,cut,body,core in photo.regions(scene,key):
                    a=meta['actor']
                    if a not in refs[key]:continue
                    ref,target=refs[key][a]
                    assert meta==ref
                    if core is None:core=np.zeros_like(body)
                    inputs=[frames[t][cut] for t in ('real',*TAGS)]
                    row=run_one(net,ph,features,inputs,valid[cut],core,body)
                    err=float(np.max(np.abs(np.asarray(row['score'])-target)))
                    assert err<2e-6,(key,a,row['score'],target)
                    records.append(dict(actor=a,raw=i,camera=c,ref_error=err,hash=meta['region_hash'],
                        pixels=int(body.sum()),inner=int(core.sum()),shape=body.shape,**row))
                    if len(records)%50==0:print(c,len(records),round(time.monotonic()-start,1),resources(),flush=True)
                    if opt.test and len(records)==5:
                        print('TEST_OK',err,records[-1]['score']);return
            name=c+'.json'
            proof[name]=save(OUT/name,dict(header=header,rows=records),opt.verify)
            counts[c]=len(records)
            print('FINISHED',c,len(records),proof[name],round(time.monotonic()-start,1),resources(),flush=True)
    for handle in handles:handle.remove()
    assert not ph.torch.cuda.is_initialized() and sum(counts.values())==2079
    print('PASS',save(OUT/'manifest.json',dict(header=header,files=proof,views=counts),opt.verify))
if __name__=='__main__':main()
