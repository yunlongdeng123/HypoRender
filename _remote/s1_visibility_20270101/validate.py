"""Count support for prior frozen hits. This program cannot train or generate supervision."""
import os,sys
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
cpus=os.sched_getaffinity(0)
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'s1_health20_20270101'))
import movies as m
from movies import N,D,sc,e,np,cv2
from cover_beams import solve
from policy import BINS,bucket
X=N.parent/H.name;ROOT=X/'contour'
proof=e.read(ROOT/'manifest.json')
assert proof['source']==e.sha(H/'contour.py')
ctx=m.context()
rolling={(s['raw'],s['camera']):s for s in e.read(N/'rolling/rolling.json')['rows']}
os.sched_setaffinity(0,cpus)
def analyze(k):
    rec,scene,src,beam,_=ctx
    out=Counter(); examples={}
    prior=e.read(D/(m.files[k]+'-probe.json'))['rows']
    for i in range(199):
        if i%25==0:print(k,i,m.space(),flush=True)
        key=i,sc.CAMS[k];f=f'{i:03}_{k}.npz'
        a=m.read_np(D/'layers'/f,rec['files'][f]['sha'])
        w=m.read_np(ROOT/f,proof['files'][f]['sha'])
        ids,lab,core,ext,dist,valid=m.neighbors(scene,key)
        assert np.array_equal(ids,w['ids'])
        ty=w['typ']
        out.update(grids=1,body=int((core|((lab>0)&(lab<255)&valid)).sum()),
                   conflicts=int(((ty>0)&(ids!=255)).sum()),supervised=int((ty>0).sum()))
        r=f'rays_{i:03}.npz'
        cloud=m.read_np(N/'cover'/r,beam[r])['hits']
        cloud=cloud[cloud['cam']==k]
        ix,z=cloud['pix'],cloud['depth']
        if not k:
            row=rolling[key];P=np.array(row['c2w'])
            Q=solve((cloud['xyz']-P[:3,3]/rec['scale'])@P[:3,:3],row,False)
            uv=Q@np.array(scene['rows'][key]['K']).T
            x,y=np.floor(uv[:,:2]/np.maximum(.05,uv[:,2:])).astype('i4').T
            ok=(x>=0)&(x<480)&(y>=0)&(y<320)&(Q[:,2]>.5)
            ix=y[ok]*480+x[ok];z=Q[ok,2]
        ref=np.full_like(ids,np.inf,dtype='f')
        np.minimum.at(ref.ravel(),ix,z)
        def cells(t):return t.reshape(320,2,480,2)
        dyn=a['prob'][1].astype('f')
        z=a['depth']
        candidate=ext[::2,::2]&np.isfinite(ref)&(cells(z).min((1,3))>0)&(cells(dyn).mean((1,3))>=.5)
        y,x=np.where(candidate)
        on=cells(z).mean((1,3))[y,x]<ref[y,x]-(.25+.015*ref[y,x])
        y,x=y[on],x[on]
        # Match reference summation order even in floating point edge cases.
        assert len(y)==prior[i]['near']['n']+prior[i]['far']['n'],(k,i,len(y),prior[i]['near']['n']+prior[i]['far']['n'])
        b=bucket(np,w['z'][y,x]); good=(ty[y,x]==1)&(b>=0)
        ahead=cells(z).mean((1,3))[y,x]<np.array(BINS)[b]
        for name,pick in [('all',np.ones(len(y),bool)),('near',dist[2*y,2*x]<=9),('far',dist[2*y,2*x]>9)]:
            out[name]+=int(pick.sum());out[name+'_direct']+=int((pick&good).sum())
            out[name+'_inside_bin']+=int((pick&good&ahead).sum())
        select=ext&(dyn>=.5)&(m.up(ty)>0)&(a['prob'][4].astype('f')>=.98)
        anchor=(i,k) in [(172,1),(58,2),(135,2)]
        if not select.any() and not anchor:continue
        pics=sc.cv.frame(scene,src,key)
        gt,pred=pics['real'],pics['F20']
        assert e.digest(pred.tobytes())==rec['files'][f]['rgb']
        orig=cv2.absdiff(gt,pred).sum(2);alone=cv2.absdiff(gt,a['static']).sum(2)
        for level in range(1,5):
            p=select&(m.up(ty)==level);tag=['','measured','transfer','silhouette','outline'][level]
            out[tag]+=int(p.sum());out[tag+'_better']+=int((orig[p]>alone[p]).sum())
            out[tag+'_mae3']+=int(orig[p].sum());out[tag+'_static3']+=int(alone[p].sum())
        if anchor:
            region=ext&(dyn>=.5)
            if k==1 or i==58:
                path=D.parent/'edges20'/('edge_'+f)
                with np.load(path) as archive:x0,y0,width,h=archive['rect']
                yy,xx=np.indices(ext.shape)
                region&=(xx>=x0)&(xx<x0+width)&(yy>=y0)&(yy<y0+(120 if k==1 else h))
                region&=(dist<=6)&sc.bg.error(gt,pred)[2]
            else:region&=(a['owner']==4)
            examples[f]=np.bincount(m.up(ty)[region],minlength=5).tolist()
    return dict(totals=dict(out),examples=examples)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:rows=list(pool.map(analyze,range(3)))
    total=sum((Counter(r['totals']) for r in rows),Counter())
    assert total['grids']==597 and total['all']==72443 and not total['conflicts']
    doc=dict(cameras=rows,total=total,witness=e.sha(ROOT/'manifest.json'),layers=e.sha(D/'layers.json'),
             source=e.sha(__file__),policy=e.sha(H/'policy.py'),checkpoint=ctx[0]['checkpoint'])
    m.dump(X/'coverage_final.json',doc)
    print(total,flush=True)
