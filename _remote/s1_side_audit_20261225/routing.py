"""Trace the loss mask back to projected boxes, without changing model training or evaluation."""
from panel import *
def checks(v):
    o=g.support(v,'instance')
    label,sta,car,sem=masks(v)
    val=g.support(v,'valid')>0
    missing=label==255
    box=np.isin(o,actors)
    bg=sem<=10
    # Conservative scenario for static RGB only, excluding the 5px ring around any non-background semantic.
    eroded=cv2.erode((val&bg).astype('B'),np.ones((11,11),'B'),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
    regions={'all':val|~val,'missing':missing,'in_box_bg':missing&box&bg&val,
        'a3_bg':missing&(o==4)&bg&val,'a7_bg':missing&(o==8)&bg&val,
        'a19_bg':missing&(o==20)&bg&val,'unknown_id':missing&(o==255)&val,
        'no_box_vehicle':missing&(o==0)&(sem>=13)&(sem<=18)&val,
        'a3_sky':missing&(o==4)&(sem==10)&val,
        'eligible':box&eroded,'eligible_no_sky':box&eroded&(sem<10)}
    rem=missing&~(regions['in_box_bg']|regions['unknown_id']|regions['no_box_vehicle'])
    regions['other']=rem
    assert not np.any(regions['eligible']&(~missing|car|~val))
    return regions
def main():
    result={};detail=[]; targets=read(HERE/'records/panel.json')
    for key,view in [(2,'left'),(3,'right')]:
        c=g.CAM[key]
        for raw in range(199):
            v=g.V[raw,c]
            regions=checks(v)
            if raw%5!=4:
                detail.append(dict(raw=raw,view=view,train=True,vals={k:[float(q.mean())] for k,q in regions.items()}))
                continue
            gt=canvas(png(v['image'])).astype('d')
            name=f'{raw:03d}_{c}.png'
            paths=[PAIRED.parent/'archive5'/name,D.parent/'job/holdout/pred'/name]
            five=str(raw) in F['by_raw']
            if five:paths.append(Y/'omni5'/f'{raw:03d}_{view}.png')
            mse=np.stack([((canvas(png(p))-gt)**2).mean(2) for p in paths])
            vals={}
            for k,z in regions.items():
                mask=cv2.resize(z.astype('B'),(832,555),interpolation=cv2.INTER_NEAREST_EXACT)[38:518]
                vals[k]=[float(mask.mean()),*(mse*mask[None]).mean((1,2)).tolist()]
            detail.append(dict(raw=raw,view=view,train=False,five=five,vals=vals))
        for split in ['train','held','early','late','five','five_late']:
            sub=[r for r in detail if r['view']==view and (r['train']==(split=='train'))]
            if split.startswith('five'):sub=[r for r in sub if r['five']]
            if split.endswith('late'):sub=[r for r in sub if r['raw']>=100]
            if split=='early':sub=[r for r in sub if r['raw']<100]
            length=1 if split=='train' else (4 if split.startswith('five') else 3)
            val={k:np.mean([r['vals'][k][:length] for r in sub],0).tolist() for k in regions}
            if split in ['five','held']:
                group=targets['groups'][split+'_'+view]
                for n,route in enumerate(NAMES[:length-1]):
                    assert abs(val['missing'][1+n]-group[route]['ignored'][1])<1.e-6
            change=None if split=='train' else np.array([-10*np.log10(r['vals']['all'][2]/r['vals']['all'][1]) for r in sub])
            result[view+'_'+split]=dict(n=len(sub),metrics=val,**(dict(delta=float(change.mean()),lower=int((change<0).sum()),ci=m.interval(sub,change)) if change is not None else {}))
    receipt=dict(views=len(detail),source=sha(Path(__file__)),groups=result,
        columns='Mean fractions of the original 480x320 train image or 832x480 held canvas. Remaining columns give RGB MSE contribution in legacy 5K, FOV 5K and where available OmniRe 5K. Delta is FOV minus legacy PSNR, paired raw blocks. late raw>=100. Subsets overlap.',
        interpretation='missing=omitted by legacy direct RGB reconstruction mask. in_box_bg=tracked vehicle box and semantic 0..10. eligible=lost background at least 5 pixels from semantic non-background and borders. Does not certify visibility or a correct semantic label. a3 uses internal ID 4.')
    save(HERE/'records/routing.json',receipt)
    for k,d in result.items():
        print(k,d['n'],d.get('delta'),d.get('lower'),{q:np.round(d['metrics'][q],4).tolist() for q in ['all','missing','a3_bg','in_box_bg','eligible','eligible_no_sky','a3_sky','no_box_vehicle']})
if __name__=='__main__':main()
