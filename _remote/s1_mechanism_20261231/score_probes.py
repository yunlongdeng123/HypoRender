"""Score frozen probes on the original common-14 mask/crop/LPIPS contract (CPU)."""
import sys,os,time,json,hashlib,shutil
from pathlib import Path
HERE=Path(__file__).resolve().parent
G=HERE.parent/'s1_geometry_20261231'
sys.path[:0]=[str(HERE),str(G)]
cores=sorted(os.sched_getaffinity(0))
from color_eval import maps,np,e,photo,ROOT,save,space
OUT=ROOT/'probe_v1'
K='acf1ca15a1a808bb6f4486c3c18da0bdc943c91d1b2e2e04b14100cdf88f534f'
def record(path,v):
    b=(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    assert path.resolve()==path and path.parent==HERE
    if path.exists():assert path.read_bytes()==b
    else:path.write_bytes(b)
    print(path.name,len(b),e.sha(path),flush=True)
def view(ctx,tag,raw):
    scene,sources,refs,header=ctx
    key=raw,'CAM_FRONT_LEFT'
    meta,prior=refs[key][tag]
    (rec,cut,body,core),=[v for v in photo.regions(scene,key) if v[0]['actor']==tag]
    assert all(rec[k]==v for k,v in meta.items())
    valid=scene['valid'][key[1]][cut]
    assert not (body&~valid).any()
    def pred(t):
        root,files=sources[t];name=e.filename(key)
        return e.image(root/name,files[name]['native'])[cut].copy()
    return e.gt_at(scene,key)[cut].copy(),pred,body,core,valid,prior
def score(ctx,ph,net,keys,path):
    space()
    doc=e.read(path);tag=doc['actor'];group=doc['group'];kind=doc['kind']
    assert path==OUT/f'{kind}_{group}_{tag}.json'
    assert doc['keys']==K and doc['checkpoint']==e.read(ROOT/'STOP_AT_10000.json')['checkpoint']
    assert doc['source']==e.sha(HERE/'probe.py') and doc['kernel']==e.sha(G/'color_weights.cpp')
    assert doc['matrices']==e.sha(G/'color_split.py') and doc['projector']==e.sha(G/'spatial_split.py')
    if kind=='temporal':
        for k in ['temporal','consistency']:assert doc['stats'][k]==e.sha(HERE/(k+'.py'))
    assert [r['raw'] for r in doc['rows']]==sorted(r['raw'] for r in keys if (r['actor'],r['group'])==(tag,group))
    old={(r['actor'],r['raw']):r for r in e.read(G/'spatial_eval.json')['observations']}
    rows=[]
    for r in doc['rows']:
        raw=r['raw']
        gt,pred,body,core,valid,prior=view(ctx,tag,raw)
        native=pred('G10')
        for a in (gt,native):a[~body]=128
        f=OUT/r['file']
        assert f.parent==OUT and e.sha(f)==r['hash']
        images=[native]
        for vals in np.load(f,allow_pickle=False):
            im=native.copy();im[body]=vals;images.append(im)
        assert len(images)==len(doc['order'])+1
        lp=[float(ph.lp(net,[gt,img],valid)[0]) for img in images]
        ps=[float(-10*np.log10(np.mean(((img[body].astype('d')-gt[body])/255)**2))) for img in images]
        err=abs(lp[0]-prior[0])
        if kind=='physical':
            for j,k in enumerate(('clone_0','clone_16','split_0','split_16'),1):
                idx=1+doc['order'].index(k)
                err=max(err,abs(lp[idx]-old[tag,raw]['lp'][j]),abs(ps[idx]-old[tag,raw]['psnr'][j]))
        assert err<2e-6
        rows.append(dict(raw=raw,lp=lp,psnr=ps,err=err,omni=prior[2],pixels=int(body.sum())))
    doc.update(rows=rows,order=['native']+doc['order'],scorer=e.sha(Path(__file__)),input=e.sha(path))
    print(tag,group,kind,dict(zip(doc['order'],np.mean([r['lp'] for r in rows],axis=0).round(6))),flush=True)
    record(HERE/path.name,doc)
def main():
    space()
    assert e.sha(ROOT/'cohort/keys.json')==K
    keys=[r for r in e.read(ROOT/'cohort/keys.json') if r['group'].startswith('left_')]
    assert len(keys)==150
    ctx=maps.data()
    sys.path.insert(0,str(e.H/'init_eval'))
    import photo as ph
    assert ph.vis.WEIGHTS==ctx[-1]['weights']
    net=ph.vis.network()
    os.sched_setaffinity(0,{cores[-2]})
    files={OUT/(k+'_'+r['group']+'_'+r['actor']+'.json') for r in keys for k in ['physical','temporal']
           if k=='temporal' or r['group']=='left_only'}
    assert len(files)==13
    end=time.monotonic()+2400
    with ph.torch.no_grad():
        while files:
            todo=sorted(p for p in files if p.exists() and time.time()-p.stat().st_mtime>1)
            for p in todo:
                if '--resume' not in sys.argv or not (HERE/p.name).exists():score(ctx,ph,net,keys,p)
                files.remove(p)
            assert time.monotonic()<end or not files
            if files:
                if '--follow' not in sys.argv:break
                time.sleep(5)
    assert not ph.torch.cuda.is_initialized()
    print('remaining',len(files))
if __name__=='__main__':main()
