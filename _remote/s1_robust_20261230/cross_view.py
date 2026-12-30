"""Fixed, paired LiDAR for 199 timestamps. No fitted shift applied to official scores."""
from pathlib import Path
import sys,json,os,hashlib
from collections import Counter
HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'s1_identity_20261230'
PAIR=HERE.parent/'scene065_consistency_20261221'
sys.path[:0]=[str(BASE),str(PAIR)]
import score_photo as s, alignment as a
from score_photo import e,cv2,np
from PIL import Image
M=e.W/PAIR.name/'motion'
Q=e.W/HERE.name
labels=['real','F10','I10','Omni40']
COMMON=[1,2,3,7,9,10,11,12,17,19,20,22,23,25]
def sources():
    assert __debug__ and not os.environ.get('CUDA_VISIBLE_DEVICES')
    assert e.sha(Path(s.__file__))=='be31fc4cbdfa191da0abce16d475b347d377d5c2c028a96a5d6902b6597d372f'
    assert e.sha(Path(a.__file__))=='44a2b7a1a637c0ea8b0556aea53e609e90a0ffc085b33e7890f9fbf001defc65'
    assert e.sha(M/'index.json')=='f96e8ad24707aa235c7d98c477b20a4c50347eae0b0ba2aaf52e27f800e7d4eb'
    scene=s.check_inputs()
    return scene,{t:s.source(t,scene)[:2] for t in labels[1:]}
def frame(scene,src,key):
    fn=e.filename(key)
    out={'real':e.gt_at(scene,key)}
    for tag,(root,files) in src.items():
        it=files[fn]
        out[tag]=e.image(root/fn,it['native'],pixels=it.get('rgb'))
    return out
def calc(l,r):
    f,b=a.peak(l,r),a.peak(r,l)
    ok=f['ok'] and b['ok']
    err=.5*(np.linalg.norm(f['xy'])+np.linalg.norm(b['xy']))
    return dict(ok=ok,px=round(float(err),5) if ok else None,forward=f['xy'] if ok else None,
        peak=round(min(f['peak'],b['peak']),5),texture=round(min(f['texture'],b['texture']),4),
        margin=round(min(f['margin'],b['margin']),5),edge=bool(f['edge'] or b['edge']))
def dual(data,i,k,pair,p,tag):
    x,y=p[:,:2],p[:,2:4]
    valid=a.valid(x)&a.valid(y)
    if valid.sum()<30:return
    left,right=[{n:a.patches(im,u[valid]) for n,im in data[j].items()} for u,j in [(x,0),(y,k)]]
    row=dict(raw=i,pair=pair,actor=f'a{tag-1}' if tag else 'static',beams=int(valid.sum()),match={})
    for n in labels:
        row['match'][n]=calc(left[n],right[n])
        if n!='real':
            for mode,l,r in [('ref_front','real',n),('ref_side',n,'real')]:
                row['match'][n+'_'+mode]=calc(left[l],right[r])
    return row
def collect():
    scene,src=sources()
    rows=[];attempts=0
    for i,m in enumerate(e.read(M/'index.json')['rows']):
        path=M/f'{i:03}.npz'
        assert m['raw']==i and e.sha(path)==m['sha256']
        if i%50==0: print(i,len(rows),flush=True)
        data={}
        for j,c in enumerate(e.CAMS):
            ims=frame(scene,src,(i,c))
            data[j]={n:a.gray(np.asarray(Image.fromarray(im).resize((832,555),Image.Resampling.BILINEAR).crop((0,38,832,518)))[:,:,::-1].copy()) for n,im in ims.items()}
        with np.load(path,allow_pickle=False) as z:
            for k,key in [(1,'LF'),(2,'FR')]:
                p=z[key]
                for t in np.unique(p[:,4].astype(int)):
                    if t and t-1 not in COMMON:continue
                    attempts+=1
                    r=dual(data,i,k,key,p[p[:,4]==t],t)
                    if r:rows.append(r)
    assert i==198
    return dict(rows=rows,attempts=attempts,script=e.sha(Path(__file__)),beams=e.sha(M/'index.json'),
        inputs={k:e.sha(d/'manifest.json') for k,(d,_) in src.items()})
def digest(rows):
    ms=[r['match'] for r in rows]
    valid=[m for m in ms if all(m[k]['ok'] for k in labels)]
    def mean(l):return round(float(np.mean(l)),5) if l else None
    res=dict(n=len(ms),beams=sum(r['beams'] for r in rows),all_ok=len(valid))
    for tag in ms[0]:
        good=[m[tag] for m in ms if m[tag]['ok']]
        close=sum(r['px']<=2 for r in good)
        res[tag]=dict(ok=len(good),le2=close,px=mean([r['px'] for r in good]),
            px_on_intersection=mean([m[tag]['px'] for m in valid if m[tag]['ok']]) if tag in labels else None,
            low_texture=sum(m[tag]['texture']<5 for m in ms),low_margin=sum(m[tag]['margin']<.015 for m in ms))
    return res
def summarize(doc):
    rows=doc['rows']
    out={k:v for k,v in doc.items() if k!='rows'}
    out['groups']={}
    for name in ['vehicle','static','static_LF','static_FR','vehicle_LF','vehicle_FR']+sorted(set(r['actor'] for r in rows)-{'static'}):
        g=[r for r in rows if (r['actor']!='static' if name.startswith('vehicle') else r['actor']==name.split('_')[0]) and ('_' not in name or r['pair']==name.split('_')[1])]
        out['groups'][name]=digest(g)
        print(name,len(g),*[out['groups'][name][l]['le2'] for l in labels])
    # Check original raw % 5 == 4 sample, without applying that restriction to evaluation.
    historical=[r for r in rows if r['actor']!='static' and r['raw']%5==4]
    old=e.read(HERE.parent/'s1_registration_20261227/records/registration.json')
    reg={r['name']:r for r in old['rows'] if 'metrics' in r}
    assert len(historical)==len(reg)==48
    for r in historical:
        q=reg["{raw:03}_{pair}_{actor}".format(**r)]
        assert q['usable']==r['beams']
        for label,t in [('real','real'),('Omni40','Omni')]:
            m=r['match'][label];u=q['metrics'][t]
            assert m['ok']==u['ok'] and (not m['ok'] or abs(m['px']-u['px'])<1e-5), (r['raw'],t,m,u)
    out['historical_checks']=len(historical)
    return out
def run():
    path=Q/'cross_view_raw.json'
    if '--read' not in sys.argv:
        doc=collect()
        path.write_text(json.dumps(doc,allow_nan=False,separators=(',',':')))
    doc=e.read(path)
    out=summarize(doc)
    out['raw_sha256']=e.sha(path)
    (HERE/'cross_view.json').write_text(json.dumps(out,allow_nan=False,indent=1)+'\n')
if __name__=='__main__':run()
