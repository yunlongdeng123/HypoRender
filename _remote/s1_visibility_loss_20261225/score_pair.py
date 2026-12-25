"""Compare two archived score.py outputs without rendering. --self reads road twice."""
import sys
from pathlib import Path
import score as s
from score import W, m, sha, read, save, np

ROOT = Path(__file__).resolve().parent
BASE = W/'s1_road_fov_20261225/road/score_pred'
TRIAL = W/'s1_visibility_loss_20261225/road/score_pred'
PIN = '216d28ac58f1c41a804c616dd7d80aab44580c0fb28b39b644f723bc516e3105'
PERIODS = ((0,100),(100,199))
METRICS = ('psnr','ssim','lpips','valid_psnr')


def load(folder):
    report = read(folder/'summary.json')
    assert report['routes']==['real','legacy','trial'] and report['views']==117
    assert report['times']==39 and not report['self_comparison']
    for name in ('inputs','visual','native','quality','rows'):
        f = folder/(name+'.json')
        assert sha(f)==report['files'][f.name], f
    inputs = read(folder/'inputs.json')['rows']
    signature = read(folder/'visual.json')['signature']
    assert signature.pop('inputs_sha256')==report['files']['inputs.json']
    quality = read(folder/'quality.json')
    rows = read(folder/'rows.json')
    for items in (inputs,quality):
        assert [(r['raw'],r['camera']) for r in items]==s.KEYS
    assert len(rows)==127
    return report, signature, inputs, quality, rows


def compare(self_only):
    assert sha(BASE/'summary.json')==PIN
    other = BASE if self_only else TRIAL
    a, sig, inputs, q, rows = load(BASE)
    b, sig2, new_inputs, new_q, new_rows = load(other)
    assert sig==sig2 and a['frozen']==b['frozen'] and a['protocol']==b['protocol']
    for r,t,x,y in zip(q,new_q,inputs,new_inputs):
        assert all(x['images'][k]==y['images'][k] for k in ('real','legacy'))
        for k in METRICS:
            assert abs(r[k][0]-t[k][0])<2e-6
            r[k]=[r[k][1],t[k][1]]
    drift=[]
    for r,t in zip(rows,new_rows):
        assert all(r[k]==t[k] for k in ('raw','pair','actor','n')) and r['n']>=30
        for k in ('mae','residual','px'):
            if r[k] is None:
                assert k=='px' and t[k] is None
                continue
            if k!='px':assert r[k][:2]==t[k][:2]
            else:
                for old,now in zip(r[k][:2],t[k][:2]):
                    if old is None or now is None:assert old is now
                    else:
                        drift.append(abs(old-now))
                        assert drift[-1]<1.e-12
            r[k]=[r[k][0],r[k][2],t[k][2]]
    vis={}
    pools={}
    for cam in ['all',*m.CAM.values()]:
        data=[v for v in q if cam=='all' or v['camera']==cam]
        assert len(data)==(117 if cam=='all' else 39)
        for lo,hi in ((0,199),*PERIODS):
            part=[r for r in data if lo<=r['raw']<hi]
            key=cam if (lo,hi)==(0,199) else f'{cam}_{lo}_{hi}'
            vis[key]={k:s.difference(part,np.asarray([r[k] for r in part],float)) for k in METRICS}
            if key==cam:
                for k in METRICS:
                    expected=[z['visual'][cam][k]['mean'][-1] for z in (a,b)]
                    np.testing.assert_allclose(vis[key][k]['mean'],expected,atol=1e-8,rtol=0)
    for r in rows:
        label=r['actor']
        pair=r['pair']
        kind='static' if label=='static' else 'vehicle'
        names={kind,label,kind+'_'+pair,label+'_'+pair}
        for lo,hi in PERIODS:
            if lo<=r['raw']<hi:
                names.add(f'{kind}_{lo}_{hi}')
                names.add(f'{kind}_{pair}_{lo}_{hi}')
        if kind=='vehicle':
            for omit in (('a7',),('a19',),('a19','a7')):
                if label not in omit:
                    names.add('without_'+'_'.join(omit))
        for name in names:
            pools.setdefault(name,[]).append(r)
    groups={}
    for name,pool in sorted(pools.items()):
        g=groups[name]=s.group(pool)
        eligible=[r for r in pool if r['px'] is not None]
        if not eligible:
            continue
        hits=[(r['px'][1] is not None,r['px'][2] is not None) for r in eligible]
        common=[r for r,hit in zip(eligible,hits) if all(hit)]
        paired=dict(eligible=len(hits),common=len(common),common_rate=len(common)/len(hits),
                    baseline_only=hits.count((True,False)),visibility_only=hits.count((False,True)),
                    neither=hits.count((False,False)))
        if common:
            x=np.array([r['px'][1:] for r in common],float)
            paired.update(s.difference(common,x),p95=np.percentile(x,95,axis=0).tolist())
        g['px_pair']=paired
        g['px']['common_rate']=g['px']['common']/len(hits)
    equal=s.actors_equal(pools['vehicle'])
    vehicle=groups['vehicle']
    assert vehicle['units']==54 and groups['static']['units']==73 and equal['mae']['n']==8
    assert vehicle['px']['eligible']==48 and vehicle['px']['matched'][:2]==[46,17]
    for kind in ('vehicle','static'):
        for k in ('mae','residual'):
            expected=[z['groups'][kind][k]['mean'][-1] for z in (a,b)]
            np.testing.assert_allclose(groups[kind][k]['mean'][1:],expected,atol=1e-8,rtol=0)
    result=dict(reference_px_roundoff=dict(values=len(drift),changed=sum(x>0 for x in drift),max_abs=max(drift)),visual_routes=['road','visibility'],routes=['real','road','visibility'],views=117,times=39,
        visual=vis,groups=groups,actor_equal=equal,rows=rows,quality=q,
        score_summaries=[PIN,sha(other/'summary.json')],scores=[a['source'],b['source']],
        source=sha(Path(__file__)),aggregation=sha(Path(s.__file__)),
        trial_pixels=[a['trial_pixels'],b['trial_pixels']],self_comparison=self_only,
        protocol=dict(a['protocol'],delta='visibility minus road', periods='[0,100) and [100,199) in raw indices',
            visual='one camera image per sample, valid_psnr separately on native valid grid',
            px='eligible excludes missing registration inputs, rate per method over eligible. Mean and P95 on real+road+visibility successes.',
            px_pair='mean and P95 on road+visibility successes only, order [road,visibility]. Both common rates use eligible denominator.',
            uncertainty='Paired intervals for mean change and success rate. P95 is descriptive. All actors and cameras resampled together.'))
    if self_only:
        for v in list(vis.values())+[equal]+list(groups.values()):
            for item in v.values():
                if isinstance(item,dict):
                    assert item.get('delta',0)==item.get('rate_delta',0)==0
                    for k in ('ci','rate_ci'):
                        assert item.get(k) in (None,[0.,0.])
        assert vehicle['px']['common']==vehicle['px_pair']['common']==17
    else:
        dest=ROOT/'records'/'pair.json'
        dest.parent.mkdir(exist_ok=True)
        save(dest,result)
        assert read(dest)==result
        print(dest,sha(dest))
    print('SELF PASS' if self_only else 'PAIRED PASS',vis['all'],vehicle,flush=True)


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in ([],['--self']):
        raise SystemExit('Run python -B score_pair.py [--self] with assertions enabled')
    compare(bool(sys.argv[1:]))
