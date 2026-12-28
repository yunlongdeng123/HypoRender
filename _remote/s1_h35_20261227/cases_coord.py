"""Recompute both ZNCC directions and retain failed cases. Export four fixed examples per model."""
from pathlib import Path
import sys,collections
root=Path(__file__).resolve().parent
sys.path[:0]=[str(root.parent/name) for name in ('s1_registration_20261227','s1_d_hires_20261227')]
from registration import *
import depth
J=W/root.name
vis=J/'figures';vis.mkdir(exist_ok=True)
samples=['044_LF_a11','079_FR_a3','119_FR_a7','154_FR_a7']
prior=read(B/'records/registration.json')
assert prior['source']==sha(B/'registration.py') and prior['input']==sha(O/'ref/index.json')
depths=read(B/'records/depth.json')['units']
def frame(tag,i,c,base,info):
    if tag in ('real','H15','Omni'):return views(i,c,True)[tag]
    key=f'{i:03}_{c}.png'
    if tag[1:]=='05':return canvas(rd(base/'pred'/key,info['files'][key]['native']))
    return canvas(rd(base/'corrected'/key,info['files'][key]['corrected']))
def measure(tag,row,base,info):
    n=row['name'];i=row['raw'];both=[1,row['side']]
    points=[];ims=[]
    for j in both:
        key=n+'_'+str(j)+'.npz'
        with np.load(O/'ref'/key) as f:
            points.append(f['canvas'][f['valid']])
        assert len(points[-1])==row['usable']
        ims.append(frame(tag,i,m.CAM[j],base,info))
    rec=dict(name=n,raw=i,actor=row['actor'],pair=row['pair'],usable=row['usable'],n=row['n'],px=None,reject=[])
    if row['usable']<30:
        rec['reject']=['few']
        return rec
    z=detail(*[a.patches(a.gray(img),xy) for img,xy in zip(ims,points)])
    if tag in ('H15','Omni','real'):
        orig=row['metrics'][tag]
        assert z['ok']==orig['ok'] and abs(z['px']-orig['px'])<1e-7
    rec.update(px=z['px'] if z['ok'] else None,reject=sorted(set(z['f']['why']+z['r']['why'])),
        directions=[{k:q[k] for k in ['peak','margin','texture','xy','why']} for q in (z['f'],z['r'])])
    assert (rec['px'] is None)==bool(rec['reject'])
    if tag=='Omni':rec['good']=depths[n]['good'][2]
    if n in samples:
        tiles=[];loc=[]
        for img,pts in zip(ims,points):
            w=208;h=126
            center=(pts.min(0)+pts.max(0))/2
            x,y=np.clip(np.floor(center-[w/2,h/2]).astype(int),[0,0],[832-w,480-h])
            tiles.append(img[y:y+h,x:x+w])
            loc.append((pts-[x,y]).round(2).tolist())
        name=vis/(n+'_'+tag+'.png')
        data=np.vstack(tiles)
        assert cv2.imwrite(str(name),data) and np.array_equal(cv2.imread(str(name)),data)
        rec.update(file=name.name,sha=sha(name),bytes=name.stat().st_size,xy=loc)
    return rec
def run(tag):
    base=J/('coord/eval' if tag=='Z05' else 'init_eval' if tag.endswith('05') else 'eval')/tag
    info={} if tag in ('real','Omni','H15') else read(base/'manifest.json')
    rows=[measure(tag,r,base,info) for r in prior['rows']]
    assert len(rows)==54 and sum(q['usable']>=30 for q in rows)==48
    if tag.isdigit():
        data={r['name']:r for r in read(root/'eval/records'/('metrics_'+tag+'.json'))['rows']}
        for r in rows:
            z=data[r['name']]['px']
            assert r['px']==(z[2] if z else None)
    result=dict(source=sha(__file__),tag=tag,checkpoint=info.get('checkpoint'),rows=rows,
       rejects=dict(collections.Counter(k for r in rows for k in r['reject'])),
       valid=sum(r['px'] is not None for r in rows),under2=sum(r['px'] is not None and r['px']<=2 for r in rows))
    save(root/'cases'/(tag+'.json'),result)
    print(tag,result['valid'],result['under2'],result['rejects'])
if __name__=='__main__':
    for tag in sys.argv[1:]:run(tag)

