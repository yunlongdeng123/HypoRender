"""Full native camera RGB. Run with drivingeditor/bin/python -Bu whole.py K05 or K10.
One CPU thread. Matches the physical 960x640 score/summary and paired estimator.
"""
import os,sys,json,argparse,hashlib,resource
sys.dont_write_bytecode=True
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
if os.nice(0)<15:os.nice(15-os.nice(0))
os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
B=Path(__file__).resolve().parent
D=B.parent/'s1_h35_20261227'
S=B.parent/'s1_vehicle_density_20261228'
sys.path.insert(0,str(D/'init_eval'))
import contract5 as k
from contract5 import read,sha
sys.path.insert(0,str(B/'score'))
from fixed_pair import Arm,archive,history,TAGS,J12
J=k.W/B.name
RGB=read(k.G/'rgb/manifest.json')
pins={D/'init_eval/contract5.py':'71dbd0633cfe960c6520a087a0a3f20d21d271c9aac687938ff79e55d4ea06ae',
      B/'score/fixed_pair.py':'4bf20ab39ed43c4fad03a07363ed55857493327299f669a144a7303c8f4fa3e3',
      D/'init_eval/photo.py':'5ba48a5a9f4395cab94013d31e1aa0ffeca6bdcbeb7eac86fe31cd4fed2de7f1',
      k.B6/'native_eval.py':'5871d1dcce86d658ee7cd0021326a084c1f4d580eb9e136a80d0b0911b3e9cda',
      k.B6/'hires_color.py':'e07839d0455b4fb25ad915c37ac6720238e721f11b8706971df82b79149f8b06'}
assert __debug__ and all(sha(p)==h for p,h in pins.items())
from photo import lp,n,vis,torch,cv2,np
KEYS=('psnr','ssim_y','lpips')
def cpu():
    assert not os.environ['CUDA_VISIBLE_DEVICES'] and not torch.cuda.is_initialized()
    assert torch.get_num_threads()==torch.get_num_interop_threads()==cv2.getNumThreads()==1
    assert len(os.sched_getaffinity(0))==1 and os.nice(0)>=15
def native(a,i,c):
    key=k.stem(i,c)+'.png'
    path=a.root/'pred'/key if a.step==5000 else a.root/key
    rec=a.info['files'][key]
    assert rec['raw']==i and rec['camera']==c and sha(path)==rec['native']
    img=cv2.imread(str(path),cv2.IMREAD_COLOR)
    assert img.dtype==np.uint8 and img.shape==(640,960,3)
    return img[:,:,::-1].copy()
def evaluate(row,arms,net):
    i,c=row['raw'],row['camera']
    gt,valid=n.gt_for(row)
    assert hashlib.sha256(gt.tobytes()).hexdigest()==RGB['holdout/physical/'+k.stem(i,c)+'.u8']
    pred=[native(a,i,c) for a in arms]
    q,_=n.measure(row,gt,valid,pred)
    q['lpips']=lp(net,[gt,*pred],valid)
    return {key:q[key] for key in ('raw','camera','pixels','support',*KEYS)}
def paired(rows):
    assert len(rows)==117 and [(r['raw'],r['camera']) for r in rows]==list(k.STAGES)
    out={}
    for name in ('all',*k.CAMS):
        q=[r for r in rows if name in ('all',r['camera'])]
        assert len(q)==(117 if name=='all' else 39)
        out[name]={t:n.paired(q,t) for t in KEYS}
    return out
def closed_photo(pair):
    folder=pair[1].root.parent/'records'/pair[1].tag
    p=folder/'photo.json'
    record=read((B if pair[1].tag=='K05' else B.parent/'s1_vehicle_lr_20261228')/f'score/records/{pair[1].tag}.json')
    assert sha(p)==record['source_files']['photo']
    q=read(p)
    assert q['status']=='PASS' and q['fit'] is None and q['weights']==vis.WEIGHTS
    assert q['order']==[a.tag+'Raw' for a in pair]
    assert q['manifests']==[a.manifest for a in pair] and q['checkpoints']==[a.checkpoint for a in pair]
    return q['views'],sha(p)
def run(tag,check):
    cpu()
    z,l=history(tag)
    past,pin=archive(tag,'whole')
    assert past['weights']==vis.WEIGHTS and past['rgb']==sha(k.G/'rgb/manifest.json')
    checks=dict(status='PASS',prior=pin)
    if check:
        if tag=='K05':
            rows,digest=closed_photo((z,l))
            assert paired(rows)==past['summary']
        else:
            for a in [z,l]:
                q=native(a,*k.STAGES[0])
                assert q.shape==(640,960,3)
        print('CHECK',tag,'historical records and native view routing passed')
        return
    trial=Arm(tag)
    assert trial.info['plan']==l.info['plan']
    arms=[l,trial]
    if tag=='K05':
        # Reuse the previous raw photo records. Both include all 117 physical views.
        rows,checks['new_photo']=closed_photo(arms)
        old,checks['reference_photo']=closed_photo([z,l])
        assert paired(old)==past['summary']
        secondary=[]
        for a,b in zip(old,rows):
            assert all(a[k1]==b[k1] for k1 in ('raw','camera','pixels','support'))
            for m in KEYS:
                assert abs(a[m][1]-b[m][0])<=(2.e-5 if m=='lpips' else 0.)
            secondary.append(dict(raw=a['raw'],camera=a['camera'],**{m:[a[m][0],b[m][1]] for m in KEYS}))
        alt=paired(secondary)
    else:
        # B12 archived the 10K aggregate, but the old Z-L per-view data
        # are absent. Read L and K once for the primary paired estimates.
        views=n.cap.views()
        net=vis.network()
        cpu()
        rows=[]
        for i,c in k.STAGES:
            rows.append(evaluate(views[i,c],arms,net))
            if len(rows)%39==0:print('Scored',len(rows),'of 117',flush=True)
        del net
        alt={}
    sums=paired(rows)
    if not alt:
        for cam,g in sums.items():
            alt[cam]={}
            for m in KEYS:
                a,b=past['summary'][cam][m]['mean'][0],g[m]['mean'][1]
                alt[cam][m]=dict(n=g[m]['n'],mean=[a,b],delta=b-a,ci95=None)
    err={m:max(abs(g[m]['mean'][0]-past['summary'][c][m]['mean'][1]) for c,g in sums.items()) for m in KEYS}
    assert err['psnr']==err['ssim_y']==0 and err['lpips']<2.e-5
    checks['max_baseline_error']=err
    cpu()
    assert all(sha(a.root/'manifest.json')==a.manifest for a in arms)
    data=dict(status='PASS',order=[t.tag for t in arms],source=sha(__file__),
        inputs=[t.manifest for t in arms],checkpoints=[t.checkpoint for t in arms],
        scorers={p.name:s for p,s in pins.items()},weights=vis.WEIGHTS,
        rgb=sha(k.G/'rgb/manifest.json'),views=len(rows),resolution=[960,640],
        view_metrics_sha256=hashlib.sha256(json.dumps(rows,sort_keys=True,allow_nan=False).encode()).hexdigest(),
        checks=checks,summary=sums,
        vs_z=dict(order=[z.tag,trial.tag],inputs=[z.manifest,trial.manifest],
                  checkpoints=[z.checkpoint,trial.checkpoint],summary=alt),
        protocol=[
          '39 held instants, three physical cameras, native 960x640. Equal view weighting. No corrected PNGs.',
          'RGB PSNR on valid pixels. SSIM-Y on the 11x11 eroded mask. LPIPS Alex v0.1 with invalid RGB set to 128.',
          'Primary K minus L. Paired 95 percent intervals resample raw//10 blocks 5000 times. Secondary K minus Z at 10K uses archived means and has no paired interval.'])
    p=B/f'whole_{tag}.json'
    k.save(p,data)
    print('PASS',p,sha(p),'peak KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print(json.dumps(dict(summary=sums['all'],checks=checks)))
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag',choices=TAGS)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    run(args.tag,args.check)

