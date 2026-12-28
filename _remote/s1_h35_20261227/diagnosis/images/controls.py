"""Optional controls on the same observations. No model edits or new calibration.
Run after images.py. Output separate from all official scores.
"""
from images import *
from scipy.spatial import cKDTree
def offsets(parts):
    keep=[v for v in parts if v['ok']]
    return [v['xy'] for v in keep] if len(keep)==2 else None
def checks(im,sel_masks,x):
    outside=[]
    # Exclude interior pixels close to any matched point, or inside its bounding rectangle.
    for cam,mask,shared in zip(im,sel_masks,x):
        y,u=np.where(mask)
        pix=(np.c_[u,y]+.5)*[832/480,555/320]-[.5,38.5]
        other=((pix<shared.min(0)-8)|(pix>shared.max(0)+8)).any(1)&a.valid(pix)
        pix=pix[other]
        assert not len(pix) or cKDTree(shared).query(pix)[0].min()>8.
        info=dict(n=len(pix))
        if len(pix)>2200:pix=pix[np.linspace(0,len(pix)-1,2200,dtype=int)]
        if len(pix)>=30:
            patch={l:a.patches(a.gray(cam[l]),pix) for l in labels}
            info.update({l:detail(patch['real'],patch[l]) for l in labels[1:]})
        outside.append(info)
    return outside
def fit(im,xy,patch,label):
    fold=np.floor((xy[0]+.5)/16).astype(int).sum(1)%2
    x,y=xy
    real=[m.interp(cam['real'],p) for cam,p in zip(im,xy)]
    plain=[m.interp(cam[label],p) for cam,p in zip(im,xy)]
    dr=real[0]-real[1]
    baseline=plain[0]-plain[1]-dr
    data=[];presence=[]
    for f in range(2):
        fit=fold==f
        if fit.sum()<30 or (~fit).sum()<30:continue
        errors=[detail(h['real'][:,fit],h[label][:,fit]) for h in patch]
        shift=offsets(errors)
        presence.append(dict(n=int(fit.sum()),aligned=shift is not None,shift=shift))
        bias=np.median(baseline[fit],axis=0)
        entry=dict(orig=abs(baseline[~fit]),bias=abs(baseline[~fit]-bias))
        if shift is not None:
            moved=[m.interp(cam[label],p+delta) for cam,p,delta in zip(im,xy,shift)]
            updated=moved[0]-moved[1]-dr
            entry.update(translation=abs(updated[~fit]),both=abs(updated[~fit]-np.median(updated[fit],0)))
        data.append(entry)
    out=dict(parts=presence)
    if len(data)==2:
        for k in ('orig','bias','translation','both'):
            if all(k in p for p in data):out[k]=simple(np.concatenate([p[k] for p in data]))
    return out
def run_controls(stage):
    folder,cert,src,target=data(stage)
    file=HERE/f'images_{stage}.json'
    primary=read(file)
    assert primary['checkpoint']==cert['checkpoint'] and primary['source']==sha(HERE/'images.py')
    rows=[]
    for t,p in zip(target,primary['rows']):
        q,im=load(folder,cert,t)
        v=q[0]['valid']
        xy=[t['canvas'][v] for t in q]
        patch=scope(*xy,im,a)
        masks,_,_,_,_,_=evidence(folder,cert,t,q)
        out=checks(im,masks,xy)
        cf={l:fit(im,xy,patch,l) for l in labels[1:]}
        for l,vals in cf.items():
            if 'orig' in vals:assert abs(vals['orig']-p['color']['within'][l]['residual'])<1.e-8
        assert t['name']==p['name']
        reg=p['metrics']
        line=dict(name=t['name'],raw=t['raw'],actor=t['actor'],n=t['n'],usable=t['usable'],
            box=p['boxes'],outside=out,crossfit=cf,reg_px={k:d['px'] for k,d in reg['cross'].items()},
            cross_xy={k:d['xy'] for k,d in reg['cross'].items()},same_xy={k:[d['xy'] for d in seq] for k,seq in reg['same'].items()},
            mixed={k:v['px'] for k,v in reg['mixed'].items()},conditional={key:dict(n=val['n'],px=[val['cross'][l]['px'] for l in labels] if 'cross' in val else None)
                for key,val in p['subsets'].items() if key in ('interior7','depth','identity','radius8_shared','radius16_shared')},
            color=p['color']['all'],depth_pass=p['visibility']['depth_pass'],gradient={k:[w['rms'] for w in vv] for k,vv in p['texture'].items()})
        rows.append(line)
    def group(actor):
        sub=[r for r in rows if r['actor']==actor]
        def avg(field):return np.mean(field,0).tolist()
        common=[r for r in sub if all(q is not None for q in r['reg_px'].values())]
        return dict(n=len(sub),beams=sum(s['usable'] for s in sub),common=len(common),summaries={l:dict(
            cross_success=sum(v['reg_px'][l] is not None for v in sub),
            mean_shift_common=simple([v['reg_px'][l] for v in common]),
            residual=avg([v['color'][l]['residual'] for v in sub]),rgb_mae=avg([v['color'][l]['rgb_mae'] for v in sub]),
            to_real_mae=avg([v['color'][l]['to_real_mae'] for v in sub]),gradient=avg([v['gradient'][l] for v in sub])) for l in labels})
    res=dict(stage=stage,checkpoint=cert['checkpoint'],analysis=sha(file),source=sha(__file__),cam=['CAM_FRONT','CAM_FRONT_RIGHT'],order=list(labels),groups={actor:group(actor) for actor in ('a3','a17')},rows=rows,notes=[
        'Outside uses the same observed object mask and camera, excluding the entire shared-ray rectangle plus eight pixels on each side. A different shift from the shared region is evidence against a uniform image translation. It is not a 3D motion estimate.',
        'For two-fold controls, alternate 16px blocks of the front image predict the remaining blocks of that pair and vice versa. Orig is the mean absolute cross-camera residual on all registration beams. Bias subtracts a per-channel median learned on the opposite half. Translation uses each camera’s independent GT-to-render shift from that half. Both uses translation then bias. A number is reported only when both held halves can be scored. No correction is saved or reused.',
        'Conditional shift arrays use order real,Z,Omni. Null denotes fewer than 30 samples or unreliable alignment. Boxes are x_min,y_min,x_max,y_max and refer to the physical resolution indicated in each key.'])
    dest=HERE/f'controls_{stage}.json';save(dest,res)
    print('PASS',dest.stat().st_size,sha(dest),res['groups'])
if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser()
 parser.add_argument('stage',type=int,choices=z.FORMAL)
 run_controls(parser.parse_args().stage)
