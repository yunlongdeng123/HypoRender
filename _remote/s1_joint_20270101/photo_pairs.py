"""Existing scene-065 LPIPS, PSNR and SSIM scorer, on precisely the short-run roster."""
import os,sys,math,hashlib,json,shutil,time
from pathlib import Path
H=Path(__file__).resolve().parent
G=H.parent/'s1_geometry_20261231'
sys.path[:0]=[str(G),str(H)]
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
import score_scan as sc
from score_scan import photo as original,e,np,cv2
import measure
sys.path.insert(0,str(e.H/'init_eval'))
import photo as ph
D=sc.ROOT/'joint01'
FIX=sc.ROOT.parent/'s1_visibility_20270101/fixed.json'
TAGS=['shape','center']
def mean(xs):
    y=[z for z in xs if z is not None]
    return math.fsum(y)/len(y) if y else None

def main(check):
    assert ph.torch.get_num_threads()==1 and not ph.torch.cuda.is_initialized()
    assert e.sha(FIX)==measure.FIXED and e.sha(original.SRC)==sc.REFS[original.SRC]
    scene=original.check_inputs()
    a=e.read(FIX)['actors']
    tests=[(name,v['i'],v['k']) for name,meta in a.items() for v in meta['views'] if not v['fit']]
    assert len(tests)==90 and len(a)==14
    net=ph.vis.network()
    table={} if check else {tag:e.read(D/tag/'render/metrics.json') for tag in TAGS}
    rows=[]
    start=time.monotonic()
    for n,(name,i,k) in enumerate(tests):
        if n%30==0:print('score',n,round(time.monotonic()-start,1),measure.free(D),flush=True)
        key=i,e.CAMS[k]
        row,cut,body,core=next(t for t in original.regions(scene,key) if t[0]['actor']==name)
        gt=e.gt_at(scene,key)
        valid=scene['valid'][key[1]]
        values={}
        for tag in (['check'] if check else TAGS):
            if check:
                if n>0:continue
                rgb=gt.copy()
            else:
                fn=f'{i:03}_{k}.png'
                dest=D/tag/'render/rgb'/fn
                ref=table[tag]['samples'][fn]
                assert e.sha(dest)==ref['rgb'] and e.digest(gt.tobytes())==ref['gt']
                rgb=cv2.imread(str(dest))[:,:,::-1]
                assert e.digest(rgb.tobytes())==ref['pixels']
            with ph.torch.no_grad():
                result=original.evaluation(row.copy(),gt[cut],rgb[cut],valid[cut],body,core,net,ph)
            values[tag]={k:v for k,v in result.items() if k not in row}
            if check: assert abs(values[tag]['target_lpips'])<1.e-7
        rows.append(dict(row,values=values))
    assert not ph.torch.cuda.is_initialized()
    active=[r for r in rows if r['pixels_480']>=128]
    names=sorted({r['actor'] for r in active})
    info=dict(roster=len(tests),active=len(active),cars=len(names),scene=e.sha(original.SRC),
        metric=e.sha(e.SRC),weights=ph.vis.WEIGHTS,photo=e.sha(Path(ph.__file__)),script=e.sha(Path(__file__)))
    print('EVAL INPUT OK',info['active'],info['cars'],ph.vis.WEIGHTS,flush=True)
    if check:return
    keys=sorted(active[0]['values']['shape'])
    actors={name:{t:{k:mean(r['values'][t][k] for r in active if r['actor']==name) for k in keys} for t in TAGS} for name in names}
    runs={t:{k:mean(actors[n][t][k] for n in names) for k in keys} for t in TAGS}
    print('PAIRED',runs,flush=True)
    info.update(actors=actors,means=runs,rows=rows,seconds=time.monotonic()-start,hashes={
        tag:e.sha(D/tag/'render/metrics.json') for tag in TAGS})
    with (D/'photo.json').open('xb') as fp:fp.write((json.dumps(info,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode())
if __name__=='__main__':
    assert sys.argv[1:] in (['check'],['score'])
    main(sys.argv[1]=='check')
