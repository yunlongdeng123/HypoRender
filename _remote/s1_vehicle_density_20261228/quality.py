"""Score all eligible actor views in the 117 frozen physical renders. No model-dependent mask."""
from pathlib import Path
import os,sys,json,hashlib,math
here=Path(__file__).resolve().parent
B9=here.parent/'s1_h35_20261227'
sys.path.insert(0,str(B9/'scale_z/photo_omni'))
import shared as sh
from shared import read,sha,save,z,OMNI,RGB
assert os.environ['CUDA_VISIBLE_DEVICES']==''
photo=z.mod('legacy_physical_photo',z.EVAL/'photo.py')
from legacy_physical_photo import cv2,np,vis,torch,n,lp
J=z.W/here.name
F=J/'figures'
F.mkdir(exist_ok=True)
old=z.J/'coord/eval/Z05'
z25=z.J/'scale_z/25000/eval'
trial=J/'score/P05'
cams={'CAM_FRONT':'F','CAM_FRONT_RIGHT':'R','CAM_FRONT_LEFT':'L'}
def im(p,h):
    assert sha(p)==h
    return cv2.imread(str(p),1)[:,:,::-1].copy()
def crop(a,b,limit):
    length=min(limit,max(96,b-a+1+24))
    start=int(np.clip((a+b+1-length)//2,0,limit-length))
    return int(start),int(start+length)
def avg(x):
    if len(x):return round(float(np.mean(x,dtype='d')),6)
def evaluate(gt,imgs,mask,valid,net):
    y,x=np.where(mask)
    x0,x1=crop(x.min(),x.max(),960);y0,y1=crop(y.min(),y.max(),640)
    box=np.s_[y0:y1,x0:x1]
    area=valid[box]
    body=mask[box];full=mask.astype('B')
    inside=cv2.erode(full,np.ones((7,7),'B'),borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)[box]
    border=(cv2.dilate(full,np.ones((7,7),'B'))[box]>0)&~inside&area
    outer=(cv2.dilate(full,np.ones((23,23),'B'))[box]>0)&~inside&~border&area
    stack=[x[box] for x in [gt,*imgs]]
    result=dict(crop_lpips=np.round(lp(net,stack,area),7).tolist(),psnr=[],ssim=[],core=[],edge=[],ring=[],mae=[],detail=[],crop_psnr=[],crop_ssim=[])
    def luma(x):return cv2.cvtColor(x.astype('f'),cv2.COLOR_RGB2GRAY)
    def db(x):return round(float(10*np.log10(255**2/np.mean(np.square(x.astype('d'))).clip(min=1.e-12))),6)
    ref=stack[0];v=luma(ref)
    u,w=n.derivative(v)
    ok=cv2.erode(area.astype('B'),np.ones((11,11),'B'),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
    assert ok.any()
    for x in stack[1:]:
        error=np.abs(ref.astype('f')-x)
        for k,m in [('core',inside),('edge',border),('ring',outer),('mae',body)]:result[k].append(avg(error[m]))
        yhat=luma(x)
        a,b=n.derivative(yhat)
        result['detail'].append(avg(np.hypot(a-u,b-w)[body&ok]))
        result['psnr'].append(db(error[body]))
        result['crop_psnr'].append(db(error[area]))
        ss=n.ssim(v,yhat)
        result['ssim'].append(avg(ss[body&ok]))
        result['crop_ssim'].append(avg(ss[ok]))
    return dict(result,xyxy=[x0,y0,x1,y1],n=int(body.sum()),inner=int(inside.sum()),band=int(border.sum()),outer=int(outer.sum())),stack
def summarize(rows,methods):
    def group(rows):
        agg={'n':len(rows)}
        for k in ('mae','psnr','ssim','crop_lpips','crop_psnr','crop_ssim','detail','edge','core','ring'):
            x=np.array([r[k] for r in rows if all(t is not None for t in r[k])])
            if len(x):
                agg[k]=dict(n=len(x),means=np.round(x.mean(0),6).tolist())
                if 'P05' in methods:
                    d=(x[:,1]-x[:,0])*(1 if k in ('psnr','ssim','crop_psnr','crop_ssim') else -1)
                    agg[k].update(better=int((d>0).sum()),worse=int((d<0).sum()))
        return agg
    out={k:group([r for r in rows if k in ('all',r['actor'],r['camera'])]) for k in ['all','F','L','R']+sorted(set(r['actor'] for r in rows))}
    for name in ('a3','a17','a7','a9'):
        for c in 'FLR':out[name+c]=group([r for r in rows if r['actor']==name and r['camera']==c])
    equal={}
    for k in out['all']:
        if k=='n':continue
        g=[v[k]['means'] for name,v in out.items() if name[0]=='a' and name[1:].isdigit() and k in v]
        equal[k]=dict(n=len(g),means=np.round(np.mean(g,0),6).tolist())
    out['actor_mean']=equal
    return out
def main(has):
    dirs={'A':old}
    if has:dirs['P05']=trial
    dirs['Z25']=z25
    meta={k:read(p/'manifest.json') for k,p in dirs.items()}
    assert meta['A']['checkpoint']==read(here/'design.json')['baseline_sha256']
    if has:assert meta['P05']['checkpoint']==read(J/'P05/job/complete.json')['sha256']
    methods=[*dirs,'Omni']
    views=n.cap.views();obs=sh.by_id(sh.omni['rows']);gt_sha=read(RGB/'manifest.json')
    actors=read(z.R/'config_C.json')['dynamic_actor_ids']
    net=vis.network();rows=[]; excluded={}; entries=[]
    for i,c in sh.EXPECTED:
        row=views[i,c];gt,valid=n.gt_for(row);name=sh.view_name(i,c)
        assert hashlib.sha256(gt.tobytes()).hexdigest()==gt_sha['holdout/physical/'+name[:-4]+'.u8']
        for k in ['instance','semantic','valid']:assert sha(row[k])==row['input_sha256'][k]
        labels=cv2.imread(row['instance'],-1);sem=np.load(row['semantic'],allow_pickle=False)
        valid0=cv2.imread(row['valid'],0)>0
        assert np.array_equal(valid[::2,::2],valid0)
        tx=obs[i,c];oo=im(OMNI/'renders'/name,tx['sha256'])
        np.testing.assert_allclose(tx['K'],np.diag([2.,2.,1.])@row['K'],rtol=0,atol=1e-8)
        ref=[im((p if k=='Z25' else p/'pred')/name,meta[k]['files'][name]['native']) for k,p in dirs.items()]+[oo]
        for t in actors:
            mask=(labels==t)&(sem>=13)&(sem<=18)&valid0
            actor='a'+str(t-1)
            if mask.sum()<128:
                if mask.any():excluded[actor]=excluded.get(actor,0)+1
                continue
            mask=mask.repeat(2,0).repeat(2,1)&valid
            result,cut=evaluate(gt,ref,mask,valid,net)
            key=f'{actor}_{i:03}_{cams[c]}'
            result.update(raw=i,actor=actor,camera=cams[c],key=key)
            rows.append(result)
            # Illustrations fixed by actor/time and orientation, independent of the trial.
            focus={'a17':(39,44,49,54),'a3':(69,79,84,94),'a7':(119,154),'a9':(119,154),'a11':(44,),'a19':(74,)}
            if has and i in focus.get(actor,()):
                fn=key+'.png'
                image=np.concatenate(cut,axis=1)[:,:,::-1]
                if not (F/fn).exists():assert cv2.imwrite(str(F/fn),image)
                assert np.array_equal(cv2.imread(str(F/fn),1),image)
                entries.append(dict(key=key,file=fn,sha=sha(F/fn),bytes=(F/fn).stat().st_size))
    assert not torch.cuda.is_initialized()
    report=dict(source=sha(__file__),weights=vis.WEIGHTS,order=methods,inputs={k:sha(p/'manifest.json') for k,p in dirs.items()},
        omni=sha(OMNI/'complete.json'),rgb=sha(RGB/'manifest.json'),summary=summarize(rows,methods),under128=excluded,
        examples=entries,rows=rows,protocol='Raw 960 physical, 39 held times. All 16 fitted actor IDs. Physical projected identity intersect semantic classes 13..18 and physical validity, >=128 original mask pixels on 480 grid. Mask doubled and intersected with 960 validity. Crop with 12px context each side, min 96x96. LPIPS-Alex v0.1 within crop, invalid gray. PSNR RGB; SSIM-Y on full valid 11x11 support. detail=Sobel gradient vector error. Core eroded 3px, edge +/-3px, ring 4 to 11px outside. Partial views included. Lower error better. Omni trained on all 597. Z25 native only.')
    save(here/('quality.json' if has else 'quality_control.json'),report)
    print(len(rows),len(entries),[(k,v['n'],v.get('crop_lpips')) for k,v in report['summary'].items() if k in ('a3','a17','all','a9','a7')])
if __name__=='__main__':main(sys.argv[1]=='final')
