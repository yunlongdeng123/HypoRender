"""Recover the five comparison times and explain the 117-view static/vehicle tradeoff."""
from sampling import *
F=read(HERE/'records/five.json')
D=W/'s1_ablate_20261223/fov/score_pred'
S=read(D/'summary.json')
ALL={**{k:W/'s1_ablate_20261223'/k for k in ('fov','camera','clock','prior')},**{k:W/'s1_camera_steps_20261223'/k for k in ('readout','pose')}}
NAMES=['legacy','fov','omni']
def canvas(im):
    return np.asarray(Image.fromarray(im).resize((832,555),Image.Resampling.BILINEAR).crop((0,38,832,518)))
def explain(v,diff):
    lab,sta,car,s=masks(v)
    idx=np.where(sta,0,np.where(lab==0,1,np.where(car,2,3))).astype('B')
    idx=cv2.resize(idx,(832,555),interpolation=cv2.INTER_NEAREST_EXACT)[38:518]
    a=np.mean(diff**2,axis=2)
    out={}
    for i,name in enumerate(['static','sky','car','ignored']):
        h=(idx==i)
        out[name]=[float(h.mean()),float((a*h).mean()),float((diff*h[:,:,None]).mean())]
    out['tile8']=float(np.mean(diff.reshape(60,8,104,8,3).mean((1,3))**2))
    out['total']=float(a.mean())
    assert abs(sum(z[1] for z in list(out.values())[:4])-out['total'])<1e-6
    return out
def main():
    meta={(r['raw'],r['camera']):r for r in read(D/'native.json')}
    trials={(r['raw'],r['view']):r for r in F['rows']}
    book=read(D/'visual.json')
    assert book['signature']['inputs_sha256']==sha(D/'inputs.json') and S['files']['visual.json']==sha(D/'visual.json')
    prior=read(HERE.parent/'s1_camera_steps_20261223/records/review.json')
    rows=[]
    for q in book['rows']:
        i,c=q['raw'],q['camera']
        view=next(a for a,b in F['source']['cameras'].items() if b==c)
        v=g.V[i,c];ref=trials.get((i,view))
        old=PAIRED.parent/'archive5'/f'{i:03d}_{c}.png'
        assert sha(Path(meta[i,c]['path']))==meta[i,c]['sha256']
        paths={'gt':v['image'],'s1':old,'fov':meta[i,c]['path']}
        if ref:paths['omni']=Y/'omni5'/f'{i:03d}_{view}.png'
        maps={}
        for name,path in paths.items():
            img=png(path)
            if ref and name!='fov':assert hashlib.sha256(img.tobytes()).hexdigest()==ref['sha256'][name],(i,c,name)
            maps['legacy' if name=='s1' else name]=canvas(img).astype('d')
        gt=maps.pop('gt')
        score={}
        for name,img in maps.items():
            diff=img-gt
            p=float(-10*np.log10(np.mean(diff**2)/255**2))
            if ref and name!='fov':assert abs(p-ref['s1' if name=='legacy' else name]['psnr'])<1e-6
            if name!='omni':assert abs(p-q['scores']['trial' if name=='fov' else 'legacy']['psnr'])<1e-5
            score[name]=dict(psnr=p,**(explain(v,diff) if view!='front' else {}))
        rows.append(dict(raw=i,view=view,scores=score))
    groups={}
    for case in ('five','held'):
        keys=NAMES if case=='five' else NAMES[:2]
        for side in ['left','right','front','all']:
            sub=[x for x in rows if (side=='all' or x['view']==side) and (case=='held' or 'omni' in x['scores'])]
            result={'n':len(sub)}
            for k in keys:
                result[k]={z:np.mean([x['scores'][k][z] for x in sub],0).tolist() for z in (sub[0]['scores'][k] if side!='all' else ['psnr'])}
            groups[case+'_'+side]=result
    assert groups['five_all']['n']==15 and groups['held_all']['n']==117
    historic={}
    for name,d in ALL.items():
        data=read(d/'score_pred/summary.json')
        assert sha(d/'score_pred/summary.json')==read(d/'result.json')['scores']['pred']
        historic[name]=dict(psnr={k:v['psnr'] for k,v in data['visual'].items()},lpips={k:v['lpips'] for k,v in data['visual'].items()},
            residual={k:data['groups'][k]['residual'] for k in ('static','vehicle','vehicle_FR','vehicle_LF','static_FR','static_LF','without_a7','a7','a19')},px=data['groups']['vehicle']['px'])
    common={k:prior['groups'][k] for k in ('static_FR','static_LF','vehicle_FR','vehicle_LF','a7_FR','a19_FR')}
    result=dict(source=sha(Path(__file__)),five_sha256=sha(HERE/'records/five.json'),routes=prior['routes'],groups=groups,matched=common,historic=historic,
        partition='Approximate domains from nearest-exact labels on the 832 canvas. Each [image area fraction, contribution to RGB MSE, contribution to signed prediction minus GT]. tile8 is MSE of 8x8 block means. Real GT and old predictions all pixel-verified against local five times. Physical 39 held times per camera.',
        rows=[r for r in rows if 'omni' in r['scores']])
    save(HERE/'records/panel.json',result)
    for k,q in groups.items():print(k,{a:round(z['psnr'],4) for a,z in q.items() if a!='n'})
    for k in ['five_left','five_right','held_left','held_right']: print(k,groups[k])
if __name__=='__main__':main()
