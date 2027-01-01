"""Frozen matched visibility/edit geometry on the exact 83 eligible actor views."""
import sys,os,io,hashlib,json,shutil
from pathlib import Path
from collections import defaultdict
import numpy as np
import cv2
H=Path(__file__).resolve().parent
N=Path('/root/autodl-tmp/_wsjob/s1_geometry_20261231')
X=N/'vis10'
Y=N/'finish25'
C=('CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT')
BASE=N.parent/'s1_visibility_20270101'
SUP=N/'editgeo/support'
D={'G10':N/'editgeo/G10','V10':X/'edits','F25':Y/'edits'}
F={'G10':N/'F10_contributions.json','V10':X/'V10_contributions.json','F25':N/'F25_contributions.json'}
sys.path.insert(0,str(H.parent/'s1_finish25_20270101'))
import handoff as h
key=lambda x:(x['actor'],x['raw'],x['camera'])
def indexed(tag):
    d=D[tag];m=d/'manifest.json'
    doc=json.loads(m.read_bytes())
    assert doc['model']==tag and doc['status']=='PASS' and not doc['optimizer_updates']
    if tag=='G10':
        assert h.digest(m.read_bytes())=='75a8897ba602d12fc10267efa915e123009028549ec8ca4efc9ed55dd2a14bc8'
    else:assert doc['checkpoint']==json.loads((d.parent/'done.json').read_bytes())['checkpoint']
    original=json.loads(F[tag].read_bytes())
    assert original['checkpoint']==doc['checkpoint'] and original['views']==len(original['rows'])==597
    totals=defaultdict(float)
    for v in original['rows'].values():
        for k,x in v['outside']['gray'].items():totals[k]+=x
    return {key(r):r for r in doc['rows']},dict(manifest=h.digest(m.read_bytes()),gray=dict(totals),checkpoint=doc['checkpoint'])
def view(tag,r,q,s):
    def layer(op):
        im,g=h.read_edit(D[tag],r,op)
        return im[::2,::2].astype('i2'),g[0]
    origin,weight=layer('identity');deleted,zero=layer('delete')
    assert not zero.any()
    body=q['body']
    rim=body & (cv2.erode(body.astype('u1'),np.ones((5,5),'u1'),borderType=0,borderValue=0)==0)
    out={}
    def put(k,a):
        out[k]=[float(a.sum(dtype='d')),int(a.size)]
    for k,m in [('body',body),('rim',rim),('near',q['near']),('exterior',q['scene']),('unknown',q['unknown']),('laser_visible',q['beam'])]:
        put(k,weight[m])
    delta=abs(origin-deleted).mean(2)
    put('delete_change',delta[q['scene']])
    put('delete_unknown_change',delta[q['unknown']])
    put('delete_reference',abs(deleted.reshape(-1,3)[s['reveal']]-s['ref_rgb'].astype('i2')).mean(1))
    for op in ('left','right'):
        rgb,owner=layer(op)
        for label in ['old','arrive','blocked']:
            ix=s[op+'_'+label]
            put(op+'_'+label,owner.ravel()[ix])
            if label=='blocked':put(op+'_wrong_front',owner.ravel()[ix]>=.5)
    for name in ['old','arrive','blocked','wrong_front']:
        out[name]=[sum(out[op+'_'+name][i] for op in ('left','right')) for i in (0,1)]
    return out

def score(tag,items):
    table,meta=indexed(tag)
    assert all(k in table for k in items)
    actors=defaultdict(lambda:defaultdict(list))
    for k,(v,s) in items.items():
        assert shutil.disk_usage(N).free>10**10
        r=table[k]
        assert int(r['code'])==int(k[0][1:])+1
        with np.load(io.BytesIO(h.checked(BASE/k[0]/v['file'],v['sha'])),allow_pickle=False) as q, \
             np.load(io.BytesIO(h.checked(SUP/s['file'],s['sha256'])),allow_pickle=False) as z:
            for name,p in view(tag,r,q,z).items():actors[k[0]][name].append(p)
    data=defaultdict(dict)
    for a,tbl in actors.items():
        for name,p in tbl.items():
            total,n=np.asarray(p).sum(axis=0)
            if n>0:data[name][a]=[float(total/n),int(n)]
    return dict(meta,results={k:dict(by_car=v,value=float(np.mean([x[0] for x in v.values()])),cars=len(v),
        samples=sum(x[1] for x in v.values())) for k,v in data.items()})
def main(dry,verify):
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
    cv2.setNumThreads(1)
    cfg=json.loads(h.checked(BASE/'fixed.json','bae586f8398630d182f39f939ebc86bc1432d1041f874ce3e9ae5a5cb5229dac'))
    plan=json.loads(h.checked(SUP/'manifest.json','194d42478ecddd40bcaedca12895da0f82a5b4bcb035b374d10a3823098c78ee'))
    roster={(a,v['i'],C[v['k']]):v for a,row in cfg['actors'].items() for v in row['views'] if not v['fit']}
    items={key(s):(roster[key(s)],s) for s in plan['rows']}
    assert len(items)==83 and len(roster)==90
    tags=('G10',) if dry else tuple(D)
    result={tag:score(tag,items) for tag in tags}
    for k,info in result.items():
        print(k,{label:round(r['value'],6) for label,r in info['results'].items() if '_' not in label},flush=True)
    if dry:return
    rng=np.random.default_rng(20270101)
    paired={}
    for name,g in result['G10']['results'].items():
        keys=sorted(g['by_car'])
        assert all({a:p[1] for a,p in t['results'][name]['by_car'].items()}==
                   {a:p[1] for a,p in g['by_car'].items()} for t in result.values())
        diff=np.array([result['V10']['results'][name]['by_car'][a][0]-g['by_car'][a][0] for a in keys])
        ci=np.quantile(diff[rng.integers(0,len(keys),size=(10000,len(keys)))].mean(1),[.025,.975])
        paired[name]=dict(delta=float(diff.mean()),lo=float(ci[0]),hi=float(ci[1]),negative=int((diff<0).sum()),
                          positive=int((diff>0).sum()),n=len(diff))
    data=dict(views=len(items),models=result,paired=paired,source=h.digest(Path(__file__).read_bytes()))
    h.publish(H/'geometry.json',(json.dumps(data,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode(),verify)
if __name__=='__main__':
    assert sys.argv[1:] in ([],['--test'],['--verify'])
    main(sys.argv[1:]==['--test'],sys.argv[1:]==['--verify'])
