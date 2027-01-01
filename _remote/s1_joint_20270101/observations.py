"""Route observed surfaces by evidence, never by rendered color. Read-only CPU audit."""
import os,sys,json,hashlib,shutil
from collections import Counter
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
sys.path[:0]=[str(H),str(H.parent/'s1_visibility_20270101')]
from run import J,D,V,read,sha,free,SEED
from policy import bucket
from measure import CASES,CAMS
def route_visible(valid,lab,road_color,extra_color):
    """Route the measured surface. Never infer an actor or static identity from color."""
    direct=valid&(lab!=255)
    filtered=valid&(lab==255)
    supplement=filtered&(road_color|extra_color)
    missing=filtered&~supplement
    assert not ((road_color|extra_color)&direct).any()
    assert np.array_equal(direct|supplement|missing,valid)
    return direct,filtered,supplement,missing

def check():
    ids=np.array([0,2,255,255,255,255])
    valid=np.array([1,1,1,1,1,0],bool)
    road=np.array([0,0,0,1,1,0],bool)
    added=np.array([0,0,0,1,0,0],bool)
    masks=route_visible(valid,ids,road,added)
    assert [int(q.sum()) for q in masks]==[2,3,2,1]
def binning():
    path=J/'review20/score'
    assert sha(path/'summary.json')=='8e0701b8a8de5007f3cfc50ef6d8143d5f51eabc807d39dce0fe256a67cc13c3'
    old=read(path/'summary.json')
    assert old['provenance']['contract']['checkpoint']==SEED
    expected=old['models']['F20']['background']
    frames={}
    for f in sorted(path.glob('block_*.json')):
        doc=read(f);signature=doc.pop('sha256')
        assert hashlib.sha256(json.dumps(doc,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()==signature
        for r in doc['frames']:
            key=r['raw'],r['camera']
            assert key not in frames
            b=r['background']
            frames[key]=np.array([b['pixels'],b['F20']['gray']],dtype='i8')
    assert set(frames)=={(i,c) for i in range(199) for c in CAMS}
    result={}
    for cam in ('all',*CAMS):
        pixels,gray=np.sum([v for (i,c),v in frames.items() if cam=='all' or c==cam],axis=0)
        ref=expected if cam=='all' else expected['by_camera'][cam]
        for field,ids in [('near',[1,3]),('outside',[0,1,2,3]),('static',[0,1]),('unknown',[2,3])]:
            assert ref[field]['gray']==gray[ids].sum() and ref[field]['pixels']==pixels[ids].sum()
        result[cam]=dict(pixels=pixels.tolist(),gray=gray.tolist())
    return result

def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and __debug__
    check();free()
    rates=binning()
    masks=J/'masks/manifest.json'
    side=J.parent/'s1_identity_20261230/side_masks/manifest.json'
    cov=J/'cover/manifest.json'
    coords=J.parent/'s1_conflict_20270101/coordinates/manifest.json'
    contour=J.parent/V.name/'contour/manifest.json'
    pins=read(H/'evidence.json')
    sources=pins['render']['shape']['sources']
    assert sha(masks)==sources['masks'] and sha(coords)==sources['coordinates']
    assert sha(side)=='1f79eb997857ba548516645ca9f236c9b15a944ef4271d80dcccaf6da5430871'
    assert sha(cov)=='dec1ef6419c5c70b9bc300aa64699e4987bd8adc42352d6dc976301fa0a6cfff'
    assert sha(contour)==pins['protocol']['evidence']
    known=read(masks);sidecfg=read(side);files=read(cov)['files']
    index=read(contour)['files']
    lookup={(r['raw'],r['k']):r for r in read(coords)['rows']}
    groups={n:Counter() for n in CASES}
    base={c:Counter() for c in CAMS}
    frame_rows=[]
    for rec in known['rows']:
        i,k=rec['raw'],rec['index'];c=CAMS[k]
        f=rec['file'];p=masks.parent/f
        assert c==rec['camera'] and sha(p)==rec['sha256']
        with np.load(p) as a:
            lab=a['train'];reason=a['reason_train']
            if k:assert np.array_equal(a['physical'],lab)
        # 240 = outside the calibrated optical domain. Never supply RGB there.
        valid=reason!=240
        assert not ((lab!=255)&~valid).any()
        ext=f'road_{i:03}_{k}.npz'
        assert sha(cov.parent/ext)==files[ext]
        with np.load(cov.parent/ext) as a:added=np.unpackbits(a['reveal']).reshape(lab.shape)>0
        road=np.zeros_like(valid)
        if k:
            key=f'{i:03}_{c}.npy'
            file=Path(sidecfg['folder'])/key
            assert sha(file)==sidecfg['masks'][key]
            road=np.unpackbits(np.load(file,allow_pickle=False)).reshape(lab.shape)>0
        direct,unknown,extra,missing=route_visible(valid,lab,road,added)
        assert direct.sum()+extra.sum()+missing.sum()==valid.sum()
        masks_dict=dict(valid=valid,ordinary=direct,unknown=unknown,static_extra=extra,no_direct_rgb=missing,
                        road=road&unknown,reveal=added&unknown,side_both=road&added&unknown)
        # Match the training projection, including the native front lens.
        key=f'{i:03}_0_native.npz' if k==0 else f
        assert sha(contour.parent/key)==index[key]['sha']
        with np.load(contour.parent/key) as a:
            assert np.array_equal(lab,a['ids'])
            typ=a['typ'];usable=(a['weight']>0)&((typ>=3)|(bucket(np,a['z'])>=0))
            assert not np.any(usable&(lab!=255))
            assert np.all((typ>=0)&(typ<=4)) and not np.any(usable&(typ==0))
        # Only classify still-uncovered real RGB samples. Even a depth
        # witness does not permit writing an actor or static label here.
        level=np.where(usable,typ,0)
        levels=['other','direct_lidar','paired_lidar','flow','contour']
        routes={'missing_'+v:missing&(level==q) for q,v in enumerate(levels)}
        assert sum(int(z.sum()) for z in routes.values())==int(missing.sum())
        masks_dict.update(routes)
        base[c].update({j:int(a.sum()) for j,a in masks_dict.items()})
        if (i,k) not in lookup:continue
        r=lookup[i,k];name=r['name']
        assert k!=0 and sha(coords.parent/r['file'])==r['sha']
        with np.load(coords.parent/r['file']) as a:y,x=a['y'],a['x']
        masks_dict.update(laser=usable&(typ<=2),repeat=usable&(typ==3),weak=usable&(typ==4),
                          no_visibility=~usable,no_color_or_visibility=missing&~usable,
                          candidate_recheck=missing&usable&(typ<=3))
        counts={key:int(m[y,x].sum()) for key,m in masks_dict.items()}
        counts.update({'reason_'+str(int(v)):int(n) for v,n in zip(*np.unique(reason[y,x],return_counts=True))})
        assert counts['valid']==len(y)==r['n']
        groups[name].update(counts)
        frame_rows.append(dict(actor=name,raw=i,counts=counts))
    assert {(r['raw'],r['camera']) for r in known['rows']}=={(i,c) for i in range(199) for c in CAMS}
    assert len(known['rows'])==597 and len(frame_rows)==14
    for name,g in groups.items():
        assert g['valid']==CASES[name][3]
        assert g['laser']+g['repeat']+g['weak']+g['no_visibility']==g['valid']
    total=Counter()
    for counts in base.values():total.update(counts)
    assert total['valid']==total['ordinary']+total['static_extra']+total['no_direct_rgb']
    assert total['unknown']==total['static_extra']+total['no_direct_rgb']
    assert sum(total['missing_'+k] for k in levels)==total['no_direct_rgb']
    hidden=read(D/'hidden.json')
    assert hidden['code']==sha(H/'occlusion.py')
    assert hidden['support']==sha(J/'editgeo/support/manifest.json')
    assert hidden['totals']['depth']==hidden['totals']['color']+hidden['totals']['discordant']
    assert len(hidden['rows'])==83
    review=dict(frozen=SEED,shape='480x320',photo=sha(H/'evidence.json'),rates=rates,
        columns=['far_static','near_static','far_unknown','near_unknown'],train=base,totals=total,
        windows=groups,frames=frame_rows,reasons=known['reasons'],occluded=hidden,
        provenance={p.name if p.name!='manifest.json' else p.parent.name:sha(p)
            for p in [Path(__file__),coords,side,masks,cov,contour,D/'hidden.json',J/'review20/score/summary.json']})
    (H/'observations.json').write_bytes((json.dumps(review,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode())
    print('PASS',rates['all'],total,dict(groups),hidden['totals'],free())
if __name__=='__main__':main()
