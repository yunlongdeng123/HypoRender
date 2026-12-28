"""Native vehicle crops. Run with drivingeditor/bin/python -Bu eval_lr.py L05 or L10.
Use --check for a short read-only fixture test without any new model or scoring output.
"""
import os,sys,json,hashlib,argparse
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.dont_write_bytecode=True
for env in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[env]='1'
B=Path(__file__).resolve().parent
D=B.parent/'s1_vehicle_density_20261228'
PINS={'quality.py':'c254425ace1ee5e60e2f662c410608ce1831cfc20b2fc37f06dbeea5646ac231',
      'quality.json':'308e94b05358d4b29607c1d8de90a6362717ecd686fc76ad2ce582a82550c972',
      'stages.json':'cc0e0aba636a05882bffe94f8ea8d9760476d2bc2aab820a34cf89bba5e6a103'}
assert __debug__ and all(hashlib.sha256((D/k).read_bytes()).hexdigest()==v for k,v in PINS.items())
sys.path.insert(0,str(D))
import quality as q
from quality import read,sha,z,sh,RGB,OMNI,n,np,cv2,vis,torch,cams
J=z.W/B.name
TAGS=['L05','L10','L15','L20','L25']
METRICS=['crop_lpips','psnr','ssim','mae','detail','core','edge','ring','crop_psnr','crop_ssim']
HIGH={'psnr','ssim','crop_psnr','crop_ssim'}
EXAMPLES={'a17_044_F','a17_049_R','a3_084_F','a3_079_R','a7_154_F','a7_119_R','a9_119_F','a11_044_L'}
def summary(rows):
    def group(items):
        info={'n':len(items)}
        for metric in METRICS:
            x=np.array([r[metric] for r in items if None not in r[metric]],dtype='d')
            if not len(x):continue
            delta=(x[:,1]-x[:,0])*(1 if metric in HIGH else -1)
            info[metric]=dict(n=len(x),means=np.round(x.mean(0),6).tolist(),better=int((delta>0).sum()),
                              worse=int((delta<0).sum()),ties=int((delta==0).sum()))
        return info
    actors=sorted({r['actor'] for r in rows})
    groups={'all':rows,**{k:[r for r in rows if k in (r['actor'],r['camera'])] for k in [*actors,'F','L','R']}}
    groups['without_a19']=[r for r in rows if r['actor']!='a19']
    groups['others']=[r for r in rows if r['actor'] not in ('a17','a3')]
    result={k:group(rr) for k,rr in groups.items()}
    for a in actors:
        for c in 'FLR':
            rr=[r for r in groups[a] if r['camera']==c]
            if rr:result[a+c]=group(rr)
    avg_rows=[]
    for a in actors:
        avg_rows.append({k:result[a].get(k,{}).get('means',[None]*3) for k in METRICS})
    result['actor_mean']=group(avg_rows)
    return result,{k:paired(rr) for k,rr in groups.items() if rr}
def paired(rows):
    blocks=sorted(set(r['raw']//10 for r in rows))
    ids=np.random.default_rng(65).integers(0,len(blocks),size=(5000,len(blocks)))
    result=dict(n=len(rows),blocks=blocks)
    for k in METRICS:
        parts=[np.asarray([r[k][1]-r[k][0] for r in rows if r['raw']//10==j and None not in r[k][:2]]) for j in blocks]
        x=np.concatenate(parts)
        if not len(x):continue
        counts=np.array([len(z) for z in parts])
        totals=np.array([z.sum() for z in parts])
        n=counts[ids].sum(1)
        ok=n>0
        draws=totals[ids].sum(1)[ok]/n[ok]
        result[k]=dict(n=len(x),mean=float(x.mean()),p95_interval=np.percentile(draws,[2.5,97.5]).tolist()
                       if np.count_nonzero(counts)>=5 else None)
    return result
def verify_view(root,cert,i,c):
    name=sh.view_name(i,c)
    item=cert['files'][name]
    assert (item['raw'],item['camera'])==(i,c)
    p=(root/'pred'/name if (root/'pred'/name).is_file() else root/name)
    a=q.im(p,item['native'])
    assert a.shape==(640,960,3)
    return a
def aligned(x,y):
    assert x==y or (x is not None and y is not None and abs(x-y)<.00002),(x,y)
def run(tag,check):
    step=int(tag[1:])*1000
    key='Z'+tag[1:]
    original=q.old if step==5000 else z.J/f'scale_z/{step}/eval'
    trial=J/'score'/tag
    if check:trial=q.trial if step==5000 else original
    roots=[original,trial]
    meta=[read(p/'manifest.json') for p in roots]
    inputs=[sha(p/'manifest.json') for p in roots]
    anchors=read(D/'quality.json')
    trajectory=read(D/'stages.json')
    col=trajectory['order'].index(key)
    targets={x['key']:x for x in trajectory['records']}
    frozen={x['key']:x for x in anchors['rows']}
    assert list(targets)==list(frozen) and len(frozen)==377
    assert meta[0]['checkpoint']==read(D/f'track_{step}.json')['checkpoint']
    expected={sh.view_name(i,c) for i,c in sh.EXPECTED}
    for m in meta:
        assert m['status']=='PASS' and m['step']==step and m['optimizer_updates']==0
        assert m['views']==117 and m['resolution']==[960,640] and set(m['files'])==expected
        assert len(m['checkpoint'])==64 and m.get('formal',True)
    if not check:
        assert meta[1]['checkpoint']!=meta[0]['checkpoint']
        assert meta[1]['tag'] in (tag,str(step),key),meta[1]['tag']
        for candidate in [J/tag/'job/complete.json',J/'L05/job/complete.json' if step==5000 else J/f'scale_z/{step}/run/complete_{step:06d}.pt.json']:
            if candidate.is_file():assert read(candidate)['sha256']==meta[1]['checkpoint']
    views=n.cap.views()
    obs=sh.by_id(sh.omni['rows'])
    gt_sha=read(RGB/'manifest.json')
    assert anchors['rgb']==sha(RGB/'manifest.json') and anchors['omni']==sha(OMNI/'complete.json')
    actors=read(z.R/'config_C.json')['dynamic_actor_ids']
    assert len(actors)==16
    assert not torch.cuda.is_initialized()
    net=vis.network()
    assert json.loads(json.dumps(vis.WEIGHTS))==anchors['weights']
    rows=[];excluded={};entries=[]
    for i,c in sh.EXPECTED:
        if check and not any(x.endswith(f'_{i:03}_{cams[c]}') for x in EXAMPLES):continue
        row=views[i,c]
        gt,valid=n.gt_for(row)
        name=sh.view_name(i,c)
        assert hashlib.sha256(gt.tobytes()).hexdigest()==gt_sha['holdout/physical/'+name[:-4]+'.u8']
        for k in ['instance','semantic','valid']:assert sha(row[k])==row['input_sha256'][k]
        labels=cv2.imread(row['instance'],-1)
        sem=np.load(row['semantic'],allow_pickle=False)
        valid0=cv2.imread(row['valid'],0)>0
        assert np.array_equal(valid[::2,::2],valid0)
        tx=obs[i,c];omni=q.im(OMNI/'renders'/name,tx['sha256'])
        np.testing.assert_allclose(tx['K'],np.diag([2.,2.,1.])@row['K'],rtol=0,atol=1e-8)
        ref=[verify_view(p,m,i,c) for p,m in zip(roots,meta)]+[omni]
        for t in actors:
            mask=(labels==t)&(sem>=13)&(sem<=18)&valid0
            actor='a'+str(t-1)
            k=f'{actor}_{i:03}_{cams[c]}'
            if check and k not in EXAMPLES:continue
            if mask.sum()<128:
                if mask.any():excluded[actor]=excluded.get(actor,0)+1
                continue
            mask=mask.repeat(2,0).repeat(2,1)&valid
            result,cut=q.evaluate(gt,ref,mask,valid,net)
            result.update(raw=i,actor=actor,camera=cams[c],key=k)
            assert all(result[u]==frozen[k][u] for u in ('key','raw','camera','actor','xyxy','n','inner','outer','band'))
            for metric in METRICS:
                aligned(result[metric][0],targets[k][metric][col])
                aligned(result[metric][2],targets[k][metric][-1])
                if check:aligned(result[metric][1],frozen[k][metric][1] if step==5000 else result[metric][0])
            rows.append(result)
            if k in EXAMPLES:
                p=J/'figures'/(tag+'_'+k+'.png')
                image=np.concatenate(cut,axis=1)[:,:,::-1]
                if check:
                    ok,enc=cv2.imencode('.png',image)
                    assert ok and np.array_equal(cv2.imdecode(enc,1),image)
                else:
                    p.parent.mkdir(exist_ok=True,parents=True)
                    if not p.exists():assert cv2.imwrite(str(p),image)
                    assert np.array_equal(cv2.imread(str(p),1),image)
                    entries.append(dict(key=k,file=p.name,sha=sha(p),bytes=p.stat().st_size))
    assert not torch.cuda.is_initialized()
    stats,intervals=summary(rows)
    if check:
        assert set(x['key'] for x in rows)==EXAMPLES
        print('SELFTEST',tag,len(rows),'frozen views, pixel and metric replay OK',stats['all']['crop_lpips'])
        return
    assert len(rows)==377 and [r['key'] for r in rows]==list(frozen) and excluded==anchors['under128']
    assert {e['key'] for e in entries}==EXAMPLES and stats['actor_mean']['n']==15
    assert inputs==[sha(p/'manifest.json') for p in roots]
    order=['A' if step==5000 else key,tag,'Omni']
    report=dict(step=step,order=order,example_order=['real',*order],source=sha(Path(__file__)),frozen=PINS,
        inputs=dict(zip(order[:2],inputs)),checkpoints={**{k:m['checkpoint'] for k,m in zip(order,meta)},'Omni':sh.omni['checkpoint']},
        rgb=anchors['rgb'],omni=anchors['omni'],weights=vis.WEIGHTS,under128=excluded,summary=stats,paired=intervals,
        examples=entries,rows=rows,protocol=anchors['protocol'].replace('Z25 native only.','All renders native, no post-fit correction.'),
        bootstrap='Trial minus matched original. Resample raw//10 time blocks as units, 5000 draws with replacement, seed 65. Percentile 95% interval for at least five nonempty blocks. Actor_mean first averages by actor. Omni trained on all 597 images.')
    dst=B/('quality_lr.json' if step==5000 else f'quality_lr_{tag}.json')
    contents=json.dumps(report,allow_nan=False,separators=(',',':'))+'\n'
    if dst.exists():assert dst.read_text()==contents
    else:
        temp=dst.with_suffix('.tmp')
        temp.write_text(contents)
        temp.replace(dst)
    print('PASS',tag,sha(dst),len(rows),len(entries),stats['all']['crop_lpips'],intervals['all']['crop_lpips'])
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('tag',nargs='?',choices=TAGS,default='L05')
    ap.add_argument('--check',action='store_true')
    args=ap.parse_args()
    run(args.tag,args.check)
