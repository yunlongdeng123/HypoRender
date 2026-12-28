"""Paired isolated-car and full-image measurements with the two previously published fixed controls.
On the instance run CUDA_VISIBLE_DEVICES='' drivingeditor/bin/python -Bu overlap.py L05 or L10.
"""
import sys,json,gc
from pathlib import Path
B=Path(__file__).resolve().parent
D=B.parent/'s1_vehicle_density_20261228'
sys.path.insert(0,str(D))
from quality import z,n,read,sha,save,im,np,cv2,cams
from contribution import state
J=z.W/B.name
ref=read(D/'quality_control.json')['rows']
patches=read(D/'blob_origin.json')['A']
def masks(row,views):
    i,t,c=row['raw'],int(row['actor'][1:])+1,row['camera']
    cam=next(k for k in cams if cams[k]==c)
    v=views[i,cam]
    gt,valid=n.gt_for(v)
    for k in ['instance','semantic','valid']:assert sha(v[k])==v['input_sha256'][k]
    labels=cv2.imread(v['instance'],-1)
    sem=np.load(v['semantic'],allow_pickle=False)
    mask=((labels==t)&(sem>=13)&(sem<=18)&valid[::2,::2]).repeat(2,0).repeat(2,1)&valid
    x0,y0,x1,y1=row['xyxy']
    box=np.s_[y0:y1,x0:x1]
    inside=cv2.erode(mask.astype('B'),np.ones((7,7),'B'),borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)[box]
    outer=(cv2.dilate(mask.astype('B'),np.ones((23,23),'B'))[box]>0)&(cv2.dilate(mask.astype('B'),np.ones((7,7),'B'))[box]==0)&valid[box]
    body=mask[box]
    assert (int(inside.sum()),int(body.sum()),int(outer.sum()))==(row['inner'],row['n'],row['outer'])
    return inside,body,outer,gt[box],valid[box]
def hit(ray,prob,number):
    limits=np.r_[0,np.bincount(ray,minlength=number).cumsum()]
    w=np.zeros(len(ray))
    for lo,hi in zip(limits,limits[1:]):
        if hi>lo:
            tr=np.cumprod(1.-prob[lo:hi])
            k=int((tr>=1.e-4).sum())
            if k:w[lo:lo+k]=prob[lo:lo+k]*np.r_[1.,tr[:k-1]]
    return w
def anchor(s,sample,r,alpha,pred,truth,valid,body):
    key=r['key']
    pts=patches[key]['centers']
    uv=np.array([(x+u,y+v) for x,y in pts for u in (-4,0,4) for v in (-4,0,4)])
    x0,y0=r['xyxy'][:2]
    ray,p,_,tag,idx=sample(s,uv+[x0,y0],1 if r['camera']=='F' else 3,r['raw'])
    car=tag==18
    full=hit(ray,p,len(uv))[car]
    ray,p,idx=ray[car],p[car],idx[car]
    isolated=hit(ray,p,len(uv))
    recon=np.bincount(ray,isolated,minlength=len(uv))
    y,x=uv.T[::-1]
    assert valid[y,x].all()
    mismatch=abs(alpha[y,x]-recon).max()
    assert mismatch<.003,(key,mismatch)
    result={'alpha_max_error':mismatch,'centers':pts}
    for i,k in enumerate(['blob','body']):
        sel=ray//9==i
        u,v=x[9*i:9*i+9],y[9*i:9*i+9]
        distance=np.abs(pred[v,u].astype('d')-truth[v,u])
        ii=idx[sel];w=isolated[sel]
        sums=np.bincount(ii,w);positive=sums[sums>0]
        result[k]=dict(n=9,proxy_body=int(body[v,u].sum()),alpha=float(alpha[v,u].mean()),
            mean_full_weight=float(full[sel].sum()/9),mae=float(distance.mean()),unique=int(len(positive)),
            top5_fraction=float(np.sort(positive)[-5:].sum()/positive.sum()) if len(positive) else None)
        if len(positive):
            a=s['dyn'][18]
            result[k].update(mean_opacity=float(np.average(a['op'][ii],weights=w)),mean_sigma_cm=float(np.average(a['size'][ii],weights=w)*100))
    return result
def calculate(tag,check=False):
    assert tag in ('L05','L10')
    base='A' if tag=='L05' else 'Z10'
    stage=int(tag[1:])*1000
    paths=[z.J/'coord/eval/Z05' if base=='A' else z.J/f'scale_z/{stage}/eval',J/'score'/tag]
    if check:assert tag=='L05';paths=paths[:1]
    arms=[base,tag][:len(paths)]
    screen={a:read((D if a=='A' else B)/f'screen_{a}.json') for a in arms}
    ref0=read(D/'screen_A.json')
    selected={r['key']:r for r in ref if r['key'] in ref0['examples']}
    assert len(selected)==26
    views=n.cap.views()
    results={k:{} for k in selected}
    collected={}
    for k,path in zip(arms,paths):
        v=screen[k]
        manifest=read(path/'manifest.json')
        assert manifest['checkpoint']==v['checkpoint'] and v['updates']==0
        assert v['draws_sha']==ref0['draws_sha'] and v['windows']==[4101,4200]
        s,sample=state(path,stage)
        collected[k]={}
        for key,row in selected.items():
            e=v['examples'][key]
            assert e['xyxy']==row['xyxy']
            x0,y0,x1,y1=row['xyxy']
            pic=im(e['file'],e['sha'])
            assert pic.shape==(y1-y0,2*(x1-x0),3)
            a=pic[:,x1-x0:,0].astype('d')/255.
            inside,body,outer,gt,valid=masks(row,views)
            mean=lambda a:float(a.mean()) if a.size else None
            results[key][k]=dict(core_alpha=mean(a[inside]),body_covered=mean(a[body]>=.5),
                outside_alpha=mean(a[outer]),outside_covered=mean(a[outer]>=.5))
            if key in patches:
                name=f"{row['raw']:03}_"+next(t for t in cams if cams[t]==row['camera'])+'.png'
                loc=(path/'pred'/name if (path/'pred'/name).exists() else path/name)
                pred=im(loc,manifest['files'][name]['native'])[y0:y1,x0:x1]
                p=anchor(s,sample,row,a,pred,gt,valid,body)
                collected[k][key]=p
                if k=='A':
                    for t in ('blob','body'):
                        assert p[t]['unique']==patches[key][t]['terms'] and abs(p[t]['alpha']-patches[key][t]['alpha'])<1.e-6
                print(k,key,p['blob'],flush=True)
        del s,sample
        gc.collect()
    summary={}
    for actor in sorted({r['actor'] for r in selected.values()}|{'all'}):
        keys=[k for k,r in selected.items() if actor in ('all',r['actor'])]
        out={'n':len(keys)}
        for m in results[keys[0]][base]:
            x=np.asarray([[results[key][k][m] for k in arms] for key in keys if results[key][base][m] is not None])
            if len(x):out[m]=x.mean(0).round(6).tolist()
        if base=='A':
            assert out['outside_alpha'][0]==read(D/'matte.json')['summary'][actor]['outside_alpha']['mean'][0]
        summary[actor]=out
    if check:return
    quality=read(B/('quality_lr.json' if tag=='L05' else 'quality_lr_'+tag+'.json'))
    figures=[]
    for e in quality['examples']:
        key=e['key']
        panels=[]
        for k in arms:
            a=screen[k]['examples'][key]
            assert screen[k]['checkpoint']==quality['checkpoints'][k]
            panels.append(np.split(im(a['file'],a['sha']),2,axis=1))
        p=J/'figures'/('isolated_'+tag+'_'+key+'.png')
        pic=np.concatenate([panels[j][i] for i in range(2) for j in range(2)],axis=1)
        if not p.exists():assert cv2.imwrite(str(p),pic[:,:,::-1])
        assert np.array_equal(cv2.imread(str(p),1)[:,:,::-1],pic)
        figures.append(dict(key=key,file=p.name,bytes=p.stat().st_size,sha=sha(p)))
    save(B/f'overlap_{tag}.json',dict(order=arms,anchors=collected,summary=summary,rows=results,examples=figures,
        source=sha(__file__),sources={str(p):sha(p) for p in [D/'blob_origin.json',D/'quality.py',D/'contribution.py',*[((D if k=='A' else B)/f'screen_{k}.json') for k in arms]]},
        protocol='26 fixed examples. Independent 8-bit actor alpha. Proxy core and ring as in prior matte.py. Two original anchor locations held fixed, each a 3x3 grid 4 px apart. Full visible contribution via depth-ordered transmittance in scene. RGB MAE on native scene render against real camera, 0-255. No model selection using these examples.'))
    print(summary['all'])
if __name__=='__main__':calculate(sys.argv[1],'--check' in sys.argv)
