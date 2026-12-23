"""How much of the excess signed-colour error comes from each car?"""
from isolate import *
import numpy as np
from itertools import combinations
def analyse(folder):
    data=read(folder/'joint.json')
    rows=[r for r in data['rows'] if r['actor']!='static']
    labels=data['routes']
    ref=labels.index('omni')
    assert len(rows)==54
    result={}
    for i,name in enumerate(labels[1:],1):
        if name=='omni':continue
        e=np.array([r['residual'][i]-r['residual'][ref] for r in rows])
        actors={}
        for tag in sorted({v['actor'] for v in rows}):
            m=np.array([r['actor']==tag for r in rows])
            actors[tag]=dict(n=int(m.sum()),excess=float(e[m].mean()),contribution=float(e[m].sum()/len(rows)))
        assert abs(sum(a['contribution'] for a in actors.values())-e.mean())<1.e-8
        pair={}
        for p in ('FR','LF'):
            m=np.array([r['pair']==p for r in rows])
            pair[p]=dict(n=int(m.sum()),excess=float(e[m].mean()),contribution=float(e[m].sum()/len(rows)))
        matched=[r for r in rows if r['px'] is not None and all(r['px'][j] is not None for j in [0,i,ref])]
        assert matched
        vals=np.asarray([[r['px'][j] for j in [0,i,ref]] for r in matched])
        result[name]=dict(gap=float(e.mean()),actors=actors,pair=pair,
            valid_intersection=dict(n=len(matched),order=['real',name,'omni'],mean=vals.mean(0).tolist(),
                p95=np.percentile(vals,95,axis=0).tolist(),actors=sorted({r['actor'] for r in matched})))
    return result
def finish():
    folder=D/'review_readout_pose'
    names=['readout','pose']
    records=A/'records'
    spec=read(folder/'review.json')
    assert spec['routes']==['real','legacy','native','omni','fov']+names
    assert (D/'pose/verified.exit').read_text().strip()=='0'
    assert sha(A/'stage_space.py')==read(D/'pose/wrapper.json')['sha256']
    report=[]
    for path in sorted((D/'pose/job').glob('*-immutable.json')):
        for item in read(path):
            src=D/'readout/job/test_R'/item['name']
            f=D/'pose/job'/item['tag']/item['name']
            assert f.samefile(src) and sha(src)==item['sha256']
            report.append(item)
    assert len(report)==10
    save(records/'cache.json',dict(files=report,wrapper=read(D/'pose/wrapper.json'),bytes=sum(i['bytes'] for i in report)))
    for f in ['joint.json','review.json']:shutil.copyfile(folder/f,records/f)
    gaps=analyse(folder)
    save(records/'gaps.json',gaps)
    for name in names:
        a=read(records/f'{name}-audit.json')
        b=read(records/f'{name}-stop.json')
        assert a['gpu_boot']==b['Boot'] and a['sha256'] in b['Gate'] and b['State']=='Stopped'
    for name in ['native','legacy','readout','pose']:
        g=gaps[name]
        print(name,g['gap'],g['pair'],sorted([(k,round(a['contribution'],3)) for k,a in g['actors'].items()],key=lambda x:-x[1]),g['valid_intersection'])
if __name__=='__main__':finish()

