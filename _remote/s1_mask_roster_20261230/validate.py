"""Check the candidate against same-time LiDAR and independent camera-track cores."""
import sys,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from confusion import *
import train_labels as tl
def new():
    return dict(sum={k:np.zeros((256,256),'i8') for k in ['all','old_480','old_117',*CAMS]},
         views={},pairs={alias(a):np.zeros(3,'i8') for a in ACT})
def run():
    file=M/'fusion/manifest.json'
    manifest=read(file)
    assert manifest['method']==sha(HERE/'fusion.py')
    index=read(M/'laser/index.json')
    assert sha(M/'laser/index.json')==manifest['laser']
    cases=['fusion','aligned','train_core','eval_core','fusion_core']
    result={s:new() for s in cases}
    pixel=Counter();scores={}
    table=views()
    for i in range(199):
        active={s:[] for s in cases}
        for k,cam in enumerate(CAMS):
            p=M/'fusion'/f'{i:03}_{cam}.npz'
            assert manifest['files'][p.name]==sha(p) and index['files'][path(i,k).name]==sha(path(i,k))
            with np.load(p,allow_pickle=False) as f:maps=dict(f.items())
            with np.load(path(i,k),allow_pickle=False) as f:lidar=dict(f.items())
            ev,side,valid,inst,sem=labels(table[i,cam])
            raw=raw_labels(i,'f') if not k else side
            u=maps['fusion']
            layers=dict(fusion=u,aligned=maps['rectified'],train_core=tl.positive_core(raw),eval_core=tl.positive_core(ev),fusion_core=tl.positive_core(u))
            for name,v in layers.items():
                active[name].append(ingest(result[name],name,i,k,v,lidar,'tr' if name=='train_core' else 'ev'))
            pixel.update(anchored=int(maps['anchored'].sum()),conflict=int(maps['conflict'].sum()),ignored=int((u==255).sum()),
                positive=int(np.isin(u,ACT).sum()),original=int((ev>0).sum()))
        for name in cases:paired(result[name],active[name])
    out=M/'quality'
    out.mkdir(exist_ok=True)
    for name,r in result.items():
        save(out/(name+'_views.json'),r['views'])
        scores[name]=summarize(r)
        print(name,*[sum(d[k] for d in scores[name]['all'].values()) for k in ('n','hit','fp')],flush=True)
    save(out/'return_scores.json',dict(method=sha(Path(__file__)),independent=sha(HERE/'train_labels.py'),
          inputs=sha(file),pixels=dict(pixel),summary=scores))
    for a in ACT:
        tag=alias(a)
        print(tag,*[(r['hit'],r['n'],r['fp']) for r in [scores[k]['all'][tag] for k in ('aligned','fusion','train_core')]],flush=True)
    for name,folder,k in [('eval',None,'fusion'),('train',M/'fusion','rectified'),('fusion',M/'fusion','fusion')]:
        s=tl.check_candidate(folder,key=k)
        print(name,s['strict']['total'],s['grouped']['total'],flush=True)
        save(out/(name+'_anchors.json'),s)
if __name__=='__main__':run()
