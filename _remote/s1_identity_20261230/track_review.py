"""Reconcile temporal/camera coverage, paired errors and per-frame attribution.
Stores only compact measurements, never model data. Support of ownership is
not identical to that of the photometric core, so they are not subtracted.
"""
from pathlib import Path
import sys,os,json,math,statistics,collections
sys.path.insert(0,str(Path(__file__).resolve().parent))
from build_runtime import J,read,sha,ACT,CAMS,save
Q=J/'score'
ALL=['a%d'%(i-1) for i in ACT]
def bykey(tag):
    doc=read(Q/(tag+'.json'))
    d={(v['actor'],v['raw'],v['camera']):v for v in doc['objects']}
    assert len(d)==len(doc['objects'])==2517
    return d
def intervals(times):
    out=[]
    for t in sorted(times):
        if not out or t>out[-1][1]+1:out.append([t,t])
        else:out[-1][1]=t
    return out
def fold(rows):
    p=[x for x in rows if x['n']>=128]
    a=[x for x in rows if x['w']]
    w=sum(v['w'] for v in a)
    own=sum(v['w']*v['o'] for v in a)/w if w else None
    w0=sum(v['w'] for v in a if v['o']<.5)
    low=[v['t'] for v in a if v['o']<.5 and v['n']>=128]
    return dict(visible=len(rows),eligible=len(p),mean_delta=statistics.mean(v['loss'] for v in p) if p else None,
        weak_ranges=intervals(low),weak_count=len(low),weighted_own=own,weight=w,weak_fraction=w0/w if w else None)
def run(dry_run=False):
    pre=bykey('F10');tag='U10' if dry_run else 'I10'
    new=bykey(tag)
    assert pre.keys()==new.keys()
    own={}
    if not dry_run:
        review=read(Q/'review10.json')
        doc=read(J/'F10_contributions.json')
        assert review['state']['checkpoint']==doc['checkpoint']
        for k,v in doc['rows'].items():
            t,c=map(int,k.split('_'))
            for a,r in v['actors'].items():
                assert r['pixels']>=32 and all(math.isfinite(j) for j in r.values())
                assert abs(sum(r[z] for z in ['own','static','other','environment'])-1)<.001
                own['a'+a,t,CAMS[c]]=r
    paired=collections.defaultdict(list)
    for key,f in sorted(pre.items()):
        a,t,c=key;v=new[key]
        assert v['region_hash']==f['region_hash'] and v['pixels_480']==f['pixels_480']
        r=own.get(key,{})
        paired[a].append(dict(t=t,c=CAMS.index(c),n=f['pixels_480'],w=r.get('pixels',0),o=r.get('own'),s=r.get('static'),
            b=r.get('other'),loss=v['target_lpips']-f['target_lpips'],base=f['target_lpips'],now=v['target_lpips']))
    assert set(paired)==set(ALL)
    out={};alert=[]
    for a in ALL:
        rows=paired[a];cams={}
        for j,c in enumerate(CAMS):
            vals=sorted((r for r in rows if r['c']==j),key=lambda x:x['t'])
            cam=cams[c]=fold(vals)
            if a!='a18' and any(t-i>=4 for i,t in cam['weak_ranges']):alert.append([a,c,cam['weak_ranges']])
        out[a]=dict(cameras=cams,summary=fold(rows),observations=[[v['t'],v['c'],v['n'],v['w']]+
            [round(v[k],6) if v[k]!=None else None for k in ('o','s','b','base','now')] for v in rows])
    main=sum(out[a]['summary']['eligible'] for a in out if a!='a18')
    assert main==2220
    if not dry_run:
        for a in ALL:
            if a!='a18':
                avg=review['score']['actors'][a]
                assert avg['n']==out[a]['summary']['eligible'] and abs(avg['delta_target']-out[a]['summary']['mean_delta'])<1e-8
        res=dict(actors=out,fields=['raw','camera_index','area_480','weight_960','own','static','other_dynamic','F10','I10'],
            cameras=CAMS,main=main,unmatched_contribution_views=len(own.keys()-pre.keys()),warnings=alert,
            review=sha(Q/'review10.json'),code=sha(Path(__file__)),checkpoint=doc['checkpoint'])
        save(Q/'tracks.json',res)
    print('SELF_TEST' if dry_run else 'TRACKS',len(pre),main,len(own),alert)
if __name__=='__main__':
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert sys.argv[1:] in ([],['--dry-run'])
    assert intervals([2,3,0,6,7,8])==[[0,0],[2,3],[6,8]]
    run(bool(sys.argv[1:]))
