"""Aggregate paired VJPs within a view first, then report per-vehicle medians."""
from pathlib import Path
from statistics import median
import hashlib,json,math
root=Path(__file__).resolve().parent
def read(s):
    return json.loads((root/(s+'.json')).read_bytes())
def sha(p):
    return hashlib.sha256((root/p).read_bytes()).hexdigest()
def summary(rows):
    def mid(f):
        vals=[v for s in rows for v in [f(s)] if v is not None]
        assert all(map(math.isfinite,vals))
        return median(vals) if vals else None
    def norm_ratio(a,b,k):
        return mid(lambda s:s['depth'][a][k]/s['depth'][b][k] if s['depth'][b][k] else None)
    ans=dict(n=len(rows),points=sum(s['count'] for s in rows),views=[s['raw'] for s in rows])
    for k in ('xyz','opacity','pose','scale'):
        q=ans[k]={}
        for u in ('visual','rgb'):
            for v in ('full','dynamic','solo','solo_conditional'):
                q[v+'_over_'+u]=mid(lambda s:s['depth'][v][k]/s[u][k] if s[u][k] else None)
        for v,b in (('full960','full'),('solo960','solo'),('solo','full'),('dynamic','full'),('solo','dynamic'),('solo_conditional','solo')):
            q[v+'_over_'+b]=norm_ratio(v,b,k)
            q[v+'_cos_'+b]=mid(lambda s:s['depth'][v]['cos_'+b][k])
        for v in ('full','dynamic','solo','solo_conditional'):
            q[v+'_cos_visual']=mid(lambda s:s['depth'][v]['cos_visual'][k])
    for m in ('full','dynamic','solo','solo_conditional','full960','solo960'):
        ans[m]={j:sum(s['depth'][m][j] for s in rows) for j in ('in_depth_band','covered')}
    ans['mixed']={}
    for part in ('far','all'):
        q=ans['mixed'][part]={}
        q['count']=sum(s['mixed'][part]['n'] for s in rows)
        q['extra_m']=sum(s['mixed'][part]['blend_extra_m'] for s in rows)
        for k in ('sum_weights','sum_signed_err_m','sum_positive_m'):
            q[k]=[sum(v) for v in zip(*(s['mixed'][part][k] for s in rows))]
        denom=sum(q['sum_positive_m'])
        q['positive_share']=[x/denom for x in q['sum_positive_m']] if denom else None
    ans['dynamic_other_nonzero']=sum(bool(s['depth']['dynamic']['other_xyz']) for s in rows)
    ans['full_static_over_own_xyz']=mid(lambda s:s['depth']['full']['static_xyz']/s['depth']['full']['xyz'] if s['depth']['full']['xyz'] else None)
    return ans
if __name__=='__main__':
    a=read('gradients')
    rows=a['samples']
    assert len(rows)==24 and a['updates']==0 and a['checkpoint']==read('score/records/S3')['checkpoint']==read('layers/S3')['checkpoint']
    assert a['coordinates']==sha('precision/summary.json') and a['cache']==sha('side/manifest.json')
    assert all(s['raw']%5!=4 and s['depth']['solo']['other_xyz']==0 and s['depth']['solo']['static_xyz']==0 for s in rows)
    groups={'all':summary(rows)}
    for actor in dict.fromkeys(s['actor'] for s in rows):
        group=[s for s in rows if s['actor']==actor]
        assert len(group)==4
        groups[actor]=summary(group)
    out=dict(checkpoint=a['checkpoint'],input=sha('gradients.json'),weight=rows[0]['weight'],groups=groups,
        method='Per-view ratio of L2 norms on parameters of the selected actor, then median over views. Zero denominators omitted. Full, dynamic and solo use the training blend. Conditional skips the background blend. Numerator is limited to selected vehicle depth rays, denominators use full-image losses. Counts sum observations. Positive shares sum positive component errors in meters for actor, static and other in that order. No Adam step.')
    (root/'gradient_summary.json').write_bytes((json.dumps(out,indent=1,allow_nan=False)+'\n').encode('utf8'))
