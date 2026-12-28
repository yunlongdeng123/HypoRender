"""Fixed road probes for a raw 5K-vs-5K comparison. No model or RGB fit."""
import contract5 as k
k.single()
import sys
sys.path.insert(0,str(k.PROJECT/'eval'))
import road as previous
import numpy as np
d=previous.ds
q=previous.legacy
def sample(p,i,c):
    name=k.stem(i,c)
    path=p.root/'depth'/(name+'.npz')
    h=previous.ARCHIVE['files'][p.tag+'/'+name] if p.history else p.info['depth'][path.name]
    receipt=k.read(path.with_suffix('.json'))
    assert receipt['camera']==c and receipt['stem']==name and receipt['delete_a3_max']==0
    assert receipt['step']==(15000 if p.history else 5000)
    assert abs(receipt['time']-d.V[i,c]['model_timestamp'])<1.e-6
    assert k.sha(path)==receipt['sha256']==h
    with np.load(path,allow_pickle=False) as f:
        arrays={field:f[field] for field in previous.FIELDS}
        if not p.history:
            rgb=f['delete_rgb']
            assert rgb.shape==(640,960,3) and rgb.dtype==np.uint8
    for key,x in arrays.items():
        assert x.shape==(640,960) and np.isfinite(x).all()
        if 'alpha' in key:assert x.min()>=-.0001 and x.max()<=1.0001
    return arrays
def run(a):
    pair=k.arms(a)
    names=tuple(p.tag for p in pair)
    q.M=d.METHODS=q.ns['LABELS']=names
    masks=q.witnesses()
    grids=d.grids(d.load_meta())
    visible={key:{layer:{} for layer in d.LAYERS} for key in previous.CONVENTIONS}
    rows=[];blocks={t:[] for t in previous.GROUPS}
    assert k.ROAD==[(i,d.CAM[j]) for i,j in d.PAIRS]
    for i,j in d.PAIRS:
        cam=d.CAM[j];tag=previous.group(i,j)
        fields=[sample(p,i,cam) for p in pair]
        for key,method in previous.CONVENTIONS.items():
            ref=grids[i,j][method]
            x,y=ref['x'],ref['y']
            for name,(depth,alpha) in d.LAYERS.items():
                opacity=np.stack([v[alpha][y,x] for v in fields],1)
                delta=np.stack([v[depth][y,x] for v in fields],1)-ref['z'][:,None]
                visible[key][name][i,j]=dict(ref,a=opacity,dz=delta)
        core,support,z=previous.masks(i,j,masks)
        part=(previous.cells(fields,'delete_alpha',support),previous.cells(fields,'delete_z',support),z,
              previous.cells(fields,'delete_alpha',core))
        blocks[tag].append(part)
        row=q.compare(*part)
        prior=q.expected[i,tag]['native960']
        assert row['core']==prior['core'] and row['supported']==prior['supported']
        if a.mode=='check':assert row==prior
        row.update(raw=i,camera=cam,group=tag,core_integrity=q.diagnostic(part[-1],core))
        rows.append(row)
        del fields
    deleted=previous.aggregate(rows,blocks,names)
    scores={}
    for domain,layer in visible.items():
        scores[domain]={}
        for name,portions in layer.items():
            r=d.summarize(portions,domain=='primary')
            if a.mode=='check':
                ref=previous.ARCHIVE[domain][name]
                for fld in ('groups','inside_both'):assert r[fld]==ref[fld]
            scores[domain][name]=r
    native={name:previous.paired_flags(v) for name,v in visible['primary'].items()}
    native['alt']=previous.paired_flags(visible['sensitivity']['static'])
    x,y,z,w=[np.stack([native[n][key] for key in sorted(native['static'])]) for n in ['static','alt','visible','delete']]
    assert d.delta(x)==scores['primary']['static']['inside_both']['paired']
    change=(x[:,0]!=x[:,1])
    confirmed=change&(x==y).all(1)
    same=dict(n=890,main=d.delta(x),alternate=d.delta(y),change_same_direction=d.delta(x[confirmed]),
        deletion_vs_unedited={name:d.delta(np.stack([z[:,j],w[:,j]],1)) for j,name in enumerate(names)})
    if a.mode=='check':assert same['main']['lost']==18 and same['main']['gain']==9
    rec=k.header(a,pair,__file__)
    rec.update(labels=names,views=len(rows),visible=scores,delete=deleted,same_beam=same,
        dependencies={'legacy':k.sha(q.__file__),'reduction':k.sha(previous.__file__),'projection':k.sha(d.CHECK),'pins':q.PINS},
        protocol=['Fixed original static LiDAR returns in 13 views. Front and right at 069,079,084,094, plus right only at 119,134,154,174,194.',
          'Each 960 sample uses floor(uv+0.5), with floor(uv) as sensitivity. Hit when alpha >= .5 and |Z error| <= .15 + .025 Z in m.',
          'The 890 common beams must pass in both cameras. Disagreement is the norm of the difference between signed Z errors along their viewing rays. Joint metrics use common model coverage.',
          'Static, unedited and deleted composites are evaluated on original visible road. Newly exposed road uses the same eroded 480 a3 core and repeated training-road projections as before, a proxy without a physical post-edit reference.',
          'Average 2x2 transmittance and sum alpha-weighted optical Z before division. Four fine rays share one proxy. Weak core alpha < .1 includes areas outside supported road.'])
    print(names,same,{g:[v['by_method'][n]['strong_supported'] for n in names] for g,v in deleted['summary'].items()})
    k.output(a,'road',rec)
if __name__=='__main__':run(k.cli())

