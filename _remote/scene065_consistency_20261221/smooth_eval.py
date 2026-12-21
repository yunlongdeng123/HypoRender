from geometry import *
from evaluate import catalog,frames,compute,load_image
from control import interp
from pilot_control import diagnostics

def main():
    book,_=catalog([])
    sm=D/'driving/smooth/outputs.json'
    qq=D/'generation/qwen_full/clip/outputs.json'
    require(read(sm)['raw_qwen']==sha(check(qq)),'wrong paired outputs')
    docs=[{(r['raw'],r['camera']):r for r in read(p)['rows']} for p in [qq,sm]]
    old=read(D/'review/clip/controlled.json')
    prior=None
    units=[]
    temp=[]
    for prev in old['frames']:
        i=prev['raw']
        views=frames(book,{},i)
        for c,name in CAM.items():
            for doc in docs:
                item=doc[i,name]
                require(item['source_condition_sha256']==book[i,name][0]['condition']['sha256'],'source')
                views[c].append(load_image(item,'frame_'))
            if prior:
                temp.append(dict(camera=name,raw=i,**diagnostics(prior[c],views[c])))
        prior=views
        with np.load(D/f'motion/{i:03}.npz') as g:
            rows,_=compute(i,views,g)
            for u,v in zip(rows,prev['units'],strict=True):
                require(all(u[k]==v[k] for k in ('group','n','raw','pair','beams')) and u['mae'][:4]==v['mae'],'baseline changed')
                if u['n']<30:continue
                p=g[u['pair']]
                p=p[[aliases.get(int(l),'static')==u['group'] for l in p[:,4]]]
                s=2 if u['pair']=='LF' else 3
                d=np.stack([interp(x,p[:,:2])-interp(y,p[:,2:4]) for x,y in zip(views[1],views[s])])
                u['real_delta_error']=np.abs(d-d[:1]).mean((1,2)).tolist()
                require(np.allclose(u['real_delta_error'][:4],v['real_delta_error'],atol=1.e-8,rtol=0),'control')
                sh=(u['shift'] or {}).get('estimates',[])
                units.append(dict(raw=i,group=u['group'],pair=u['pair'],n=u['n'],mae=u['mae'],residual=u['real_delta_error'],
                               px=[w['px'] if w['ok'] else None for w in sh]))
    result={}
    for name in ('vehicle','a17','a11','static'):
        ts=[u for u in units if u['group']==name or (name=='vehicle' and u['group']!='static')]
        selected=[u['px'] for u in ts if u['px'] and None not in u['px']]
        result[name]=dict(n=len(ts),mae=np.mean([u['mae'] for u in ts],0).tolist(),residual=np.mean([u['residual'] for u in ts],0).tolist(),
            matches=np.sum([[w is not None for w in u['px']] for u in ts],0).tolist(),common=len(selected),
            px=np.mean(selected,0).tolist() if selected else None)
    result['temporal']={k:np.mean([r[k] for r in temp],axis=0).tolist() for k in ('coverage','rgb_abs','temporal_error_vs_real','change_vs_35k')}
    require(len(temp)==36 and len(units)==51,'coverage')
    out=dict(script=sha(check(__file__)),smooth=sha(check(sm)),original=sha(check(qq)),routes=['real','native','recam','qwen','smooth'],
       results=result,units=units,temporal=temp)
    save(D/'driving/smooth_eval.json',out)
    print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
