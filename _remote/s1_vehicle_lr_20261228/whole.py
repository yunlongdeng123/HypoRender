"""Full native camera RGB. Run with drivingeditor/bin/python -Bu whole.py L05 or L10.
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
TAGS=['L05','L10','L15','L20','L25']
J=k.W/B.name
RGB=read(k.G/'rgb/manifest.json')
pins={D/'init_eval/contract5.py':'71dbd0633cfe960c6520a087a0a3f20d21d271c9aac687938ff79e55d4ea06ae',
      S/'stage_geometry.json':'6ec8663f4a87719b3aaccc53e5ab3309b05de5d7eabd9da6b9b1a340bfee369d',
      D/'init_eval/photo.py':'5ba48a5a9f4395cab94013d31e1aa0ffeca6bdcbeb7eac86fe31cd4fed2de7f1',
      k.B6/'native_eval.py':'5871d1dcce86d658ee7cd0021326a084c1f4d580eb9e136a80d0b0911b3e9cda',
      k.B6/'hires_color.py':'e07839d0455b4fb25ad915c37ac6720238e721f11b8706971df82b79149f8b06'}
assert __debug__ and all(sha(p)==h for p,h in pins.items())
from photo import lp,n,vis,torch,cv2,np
KEYS=('psnr','ssim_y','lpips')
class Capture:
    def __init__(self,tag):
        self.tag=tag
        self.step=int(tag[1:])*1000
        base=k.JOB/'coord/eval/Z05' if self.step==5000 else k.JOB/f'scale_z/{self.step}/eval'
        self.root=base if tag[0]=='Z' else J/'score'/tag
        self.manifest=sha(self.root/'manifest.json')
        rec=self.info=read(self.root/'manifest.json')
        assert rec['tag'] in (tag,str(self.step),'Z'+tag[1:])
        assert rec['step']==self.step and rec['status']=='PASS' and rec.get('formal',True)
        assert rec['optimizer_updates']==0 and rec['views']==117 and rec['resolution']==[960,640]
        assert rec['held']==k.HELD and set(rec['files'])=={k.stem(i,c)+'.png' for i,c in k.STAGES}
        self.checkpoint=rec['checkpoint']
        prior=read(S/'stage_geometry.json')
        if tag[0]=='Z':
            assert self.manifest==prior['inputs'][prior['steps'].index(self.step)]
        else:
            path=Path(rec['checkpoint_path'])
            assert path.is_relative_to(J) and path.name==f'complete_{self.step:06d}.pt'
            assert read(path.with_suffix('.pt.json'))['sha256']==self.checkpoint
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
def verify(arms,rows,summary):
    # A (D05 vs Z05) and L05 (Z05 vs L05) each store their trial in column 1.
    paths=[S/'score/records/A.json',B/'score/records/L05.json']
    assert sha(paths[0])=='b0824af2df1ec5d494839679321e8c19f155513d524ded666c046f28cf252751'
    assert sha(paths[1])=='aa21f56ae66f686d2b8f3f46edaff5d383f5e40e655682fa3aa52994e12eb8bb'
    archive=J/'score/records/L05/photo.json'
    assert sha(archive)==read(paths[1])['source_files']['photo']
    prior=read(archive)
    assert prior['weights']==vis.WEIGHTS and prior['fit'] is None
    assert prior['order']==['Z05Raw','L05Raw'] and len(prior['views'])==len(rows)
    assert prior['manifests']==[a.manifest for a in arms]
    def check(x,y,key):
        err=float(np.max(abs(np.asarray(x)-y)))
        assert err==0 or key=='lpips' and err<2.e-5,(key,err)
        return err
    by_view={key:0. for key in KEYS}
    for new,old in zip(rows,prior['views']):
        for key in ('raw','camera','pixels','support'):assert old[key]==new[key]
        for key in KEYS:by_view[key]=max(by_view[key],check(new[key],old[key],key))
    rec={}
    for j,p in enumerate(paths):
        q=read(p)
        assert q['checkpoint']==arms[j].checkpoint and q['manifest']==arms[j].manifest
        assert q['views']==117 and set(q['photo'])==set(summary)
        errors={key:max(check(g[key]['mean'][j],q['photo'][cam][key],key) for cam,g in summary.items()) for key in KEYS}
        rec[q['label']]=dict(sha256=sha(p),max_error=errors)
    return dict(status='PASS',archive=sha(archive),per_view_max_error=by_view,summary=rec)
def run(tag):
    cpu()
    arms=[Capture(t) for t in ('Z'+tag[1:],tag)]
    assert arms[0].info['plan']==arms[1].info['plan']
    shots=n.cap.views()
    net=vis.network()
    cpu()
    rows=[]
    for i,c in k.STAGES:
        rows.append(evaluate(shots[i,c],arms,net))
        if len(rows)%39==0:print('Scored',len(rows),'of 117',flush=True)
    assert len(rows)==117 and [ (q['raw'],q['camera']) for q in rows ]==list(k.STAGES)
    del net
    cpu()
    sums={}
    for name in ('all',*k.CAMS):
        views=[r for r in rows if name in ('all',r['camera'])]
        assert len(views)==(117 if name=='all' else 39)
        sums[name]={key:n.paired(views,key) for key in KEYS}
    checks=verify(arms,rows,sums) if tag=='L05' else None
    assert all(sha(a.root/'manifest.json')==a.manifest for a in arms)
    data=dict(status='PASS',order=[t.tag for t in arms],source=sha(__file__),
        inputs=[t.manifest for t in arms],checkpoints=[t.checkpoint for t in arms],
        scorers={p.name:s for p,s in pins.items()},weights=vis.WEIGHTS,
        rgb=sha(k.G/'rgb/manifest.json'),views=len(rows),resolution=[960,640],
        view_metrics_sha256=hashlib.sha256(json.dumps(rows,sort_keys=True,allow_nan=False).encode()).hexdigest(),
        checks=checks,summary=sums,protocol=[
          '39 held instants, three physical cameras, native 960x640. Equal view weighting. No corrected PNGs.',
          'RGB PSNR on valid pixels. SSIM-Y on the 11x11 eroded mask. LPIPS Alex v0.1 with invalid RGB set to 128.',
          'Delta is trial minus Z. Paired 95 percent intervals resample raw//10 blocks 5000 times.'])
    p=B/f'whole_{tag}.json'
    k.save(p,data)
    print(p,sha(p),'peak KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print(json.dumps(dict(summary=sums,checks=checks)))
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag',choices=TAGS)
    run(parser.parse_args().tag)

