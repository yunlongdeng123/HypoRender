"""Frozen original-path evidence. All positional comparisons explicitly intersect valid estimates."""
from omni_map import *
from evaluate import sample
from control import interp
from alignment import shifts
from summarize import interval
import csv

def summarize(rows):
    selected=[z for z in rows if z['n']>=30]
    if not selected:return None
    def stats(r,a):
        n=np.array(a)
        d=n[:,-1]-n[:,1]
        return dict(mean=n.mean(0).tolist(),p95=np.percentile(n,95,axis=0).tolist(),
            delta=float(d.mean()),decrease=int(sum(d<0)),blocks=len(set(x['raw']//10 for x in r)),
            ci=interval(r,d) if len({x['raw'] for x in r})>6 else None)
    out=dict(n=len(selected),frames=len(set(z['raw'] for z in selected)),points=sum(z['n'] for z in selected))
    for k in ('mae','residual'):
        out[k]=stats(selected,[z[k] for z in selected])
    pool=[z for z in selected if z['px'] is not None]
    if pool:
        matched=[sum(z['px'][i] is not None for z in pool) for i in range(5)]
        out['eligible']=len(pool)
        out['matched']=matched
        for key,ids in [('base',[0,1,4]),('shared',list(range(5))),('native_pair',[1,4])]:
            joint=[z for z in pool if all(z['px'][i] is not None for i in ids)]
            if not joint:out[key]=dict(n=0);continue
            a=np.array([[z['px'][i] for i in ids] for z in joint])
            m=stats(joint,a) if key!='native_pair' else dict(mean=a.mean(0).tolist(),p95=np.percentile(a,95,axis=0).tolist())
            out[key]=dict(n=len(joint),names=[ROUTES[i] for i in ids],**m)
    return out

def group(z):
    actor=z['group']
    name='vehicle' if actor!='static' else 'static'
    names=[name,name+'_'+z['pair'],name+('_held' if z['raw']%5==4 else '_fit'),name+('_first' if z['raw']<99 else '_second')]
    if name=='vehicle':
        names+=[actor]
        if actor!='a19':names+=['without_a19']
    return names

def score(tag):
    out=O/tag
    ref=D/'joined_r'
    m=read(out/'inputs.json')
    require(m['tag']==tag and m['routes']==ROUTES and m['plan']==sha(check(O/'plan.json')),'binding')
    book={(r['raw'],r['camera']):r for r in m['rows']}
    times=SIX if tag=='six' else list(range(199))
    require(len(book)==len(m['rows'])==3*len(times),'coverage')
    proof=read(ref/'light/paired_routes.json','7cda49bbf661297955ed9491e011e3290619aaba0763590af4dcbf0b22e68971')
    old=read(ref/'all/results.json',proof['result_sha256'])
    control=read(ref/'control.json',proof['controls_sha256'])
    require(old['routes']==ROUTES[:4],'order')
    originals={(y['raw'],y['pair'],y['group']):dict(**x,rr=y['real_delta_error']) for x,y in zip(old['rows'],control['rows'],strict=True)}
    index=read(D/'motion/index.json')
    rows=[]
    for i in times:
        ims={}
        for c,camera in CAM.items():
            r=book[i,camera]
            imgs=[cv2.imdecode(np.frombuffer(check(r['images'][k]['path'],r['images'][k]['sha256']),np.uint8),-1) for k in ROUTES]
            require(all(x.shape==(480,832,3) for x in imgs),'shape')
            ims[c]=imgs
        with np.load(io.BytesIO(check(D/f'motion/{i:03}.npz',index['rows'][i]['sha256'])),allow_pickle=False) as g:
            for side,pair in SIDES.items():
                p=g[pair]
                if not len(p):continue
                a,b=p[:,:2],p[:,2:4]
                both=list(zip(ims[1],ims[side]))
                mae=np.stack([np.mean(abs(sample(x,a)-sample(y,b)),axis=1) for x,y in both],1)
                diff=np.stack([interp(x,a)-interp(y,b) for x,y in both],1)
                for v in np.unique(p[:,4]):
                    sel=p[:,4]==v
                    name=aliases.get(int(v),'static')
                    x=originals[i,pair,name]
                    beams=sha(p[sel,6].astype('<i4').tobytes())
                    require(beams==x['beams'] and sel.sum()==x['n'],'point support')
                    err=mae[sel].mean(axis=0,dtype='d').tolist()
                    signed=np.mean(abs(diff[sel]-diff[sel,:1]),axis=(0,2)).tolist()
                    require(np.allclose(err[:4],x['mae'],atol=1.e-6,rtol=0) and np.allclose(signed[:4],x['rr'],atol=1.e-9,rtol=0),'color')
                    px=None
                    if name!='static':
                        s=shifts(ims,side,p,sel)
                        require(s['samples']==x['shift']['samples'],'patch mask')
                        if 'estimates' in s:
                            require(s['estimates'][:4]==x['shift']['estimates'],'position')
                            px=[e['px'] if e['ok'] else None for e in s['estimates']]
                    rows.append(dict(raw=i,pair=pair,group=name,n=int(sel.sum()),mae=err,residual=signed,px=px))
        if i%40==0:print('AUDITED',i,len(rows),flush=True)
    require(len(rows)==sum(z[0] in times for z in originals),'all support')
    by={}
    for z in rows:
        for k in group(z):by.setdefault(k,[]).append(z)
    groups={k:summarize(v) for k,v in by.items()}
    buf=io.StringIO()
    writer=csv.writer(buf)
    writer.writerow(['raw','pair','actor','points','s1_fit']+[f'{k}_{r}' for k in ('mae','residual','px') for r in ROUTES])
    for x in rows:writer.writerow([x['raw'],x['pair'],x['group'],x['n'],int(x['raw']%5!=4)]+sum([x[k] or [None]*5 for k in ('mae','residual','px')],[]))
    csvfile=out/'observations.csv'
    if csvfile.exists():require(check(csvfile)==buf.getvalue().encode(),'csv')
    else:csvfile.write_bytes(buf.getvalue().encode())
    result=dict(tag=tag,calibration=sha(check(O/'plan.json')),inputs=sha(check(out/'inputs.json')),program=sha(check(__file__)),routes=ROUTES,
        times=times,views=len(book),matched_support_rows=len(rows),tot_points=sum(z['n'] for z in rows),groups=groups,
        baseline=sha(check(ref/'light/paired_routes.json')),csv=sha(check(csvfile)),s1_fit=sum(i%5!=4 for i in times),omni_fit=len(times))
    once(out/'consistency.json',result)
    print('VEHICLE',groups['vehicle'])
    print('STATIC',groups['static'])
if __name__=='__main__':score(sys.argv[1])
