"""Evaluate D scaling on the same 39 held times. Raw and calibrated images stay paired."""
from pathlib import Path
import argparse,sys
from itertools import combinations
HERE = Path(__file__).resolve().parent
A = HERE.parent
S = A.parent/'s1_surface_20261226'
M = A.parent/'s1_median_seam_20261226'
sys.path.insert(0,str(S))
import score as s
sys.path.insert(0,str(M))
import score_pair as pair
from score_pair import W,read,save,sha,np

D = W/A.name
V = W/M.name
OLD = W/S.name
SCORE_PIN = '62d08b7e31d288d4517311c95093e2ab6e2edfa84089b6b6eb88ed1424951c80'
NAMES = ('A5K','D5K','D10K','D15K')
assert __debug__ and sha(s.__file__)==SCORE_PIN
assert sha(pair.__file__)=='4d6d706dc1192799fdcd2fd0a66050dceae5d9050389fb968eb31388b874ce81'
assert sha(S/'records/visual.json')=='aa9d823fda01e10dc3d6c28cb885efd73b562f01837c9e312d550e1dac2f7f0d'
PRIOR = read(S/'records/visual.json')
PINS = dict(zip(PRIOR['visual_labels'],PRIOR['scores']))


def folders(name):
    if name=='A5K':
        return pair.BASE,V/'score_supported',OLD/'appearance/A'
    root = {'D5K':OLD/'D','D10K':D/'10k','D15K':D/'15k'}[name]
    return root/'score_pred',root/'score_color',root/'appearance'


def check_output(name,raw,color,app):
    q = read(app/'metrics.json')
    captured = read(app/'capture.json')
    fitted = read(app/'fit.json')
    job = raw.parent/'job'
    stage = int(name[1:-1])*1000
    assert q['checkpoint']==read(job/'complete.json')['sha256']==captured['checkpoint']==fitted['checkpoint']
    assert len(q['frames'])==39 and q['predictions_sha']==sha(app/'predictions.json')
    assert q['hashes']['baseline']==sha(job/'holdout/manifest.json')
    assert q['hashes']['capture']==sha(app/'capture.json')==fitted['capture_sha']
    assert q['hashes']['fit']==sha(app/'fit.json')
    assert captured['train']==fitted['training']==[i for i in range(199) if i%5!=4]
    assert captured['held']==list(s.HELD)
    if stage==5000:
        assert q['hashes']['source']==sha(S/'appearance/post.py')
        for label,folder in [(name[0],raw),(name[0]+'+',color)]:
            assert PINS[label]['sha256']==sha(folder/'summary.json')
    else:
        assert q['hashes']['source']==sha(HERE/'post.py')
        meta = read(app/'stage.json')
        assert meta['source']==sha(HERE/'capture.py') and meta['capture_sha']==q['hashes']['capture']
        assert q['step']==stage==meta['step'] and q['checkpoint']==meta['checkpoint']
    # Every PNG submitted to score.py must originate from the paired export.
    ref = {k[:-4]+'.png':v['prediction'] for k,v in captured['files'].items() if 'prediction' in v}
    fixed = {x['file']:x['sha'] for x in read(app/'predictions.json')['rows']}
    assert len(ref)==len(fixed)==117
    for index,(folder,expected) in enumerate(((raw,ref),(color,fixed))):
        scores = read(folder/'summary.json')
        native = read(folder/'native.json')
        assert [(x['raw'],x['camera']) for x in native]==s.KEYS
        actual = {f"{x['raw']:03}_{x['camera']}.png":x['sha256'] for x in native}
        assert actual==expected,folder
        for c in q['psnr']:
            assert abs(q['psnr'][c]['mean'][index]-scores['visual'][c]['psnr']['mean'][-1]) < 1e-8
    return {k:q[k] for k in ('checkpoint','seam','sky','psnr','hashes','predictions_sha')}


def run(names=NAMES):
    dirs,labels,appearance = [],[],{}
    for name in names:
        raw,color,app = folders(name)
        appearance[name] = check_output(name,raw,color,app)
        labels.extend([name,name+'+'])
        dirs.extend([raw,color])
    assert len({q['checkpoint'] for q in appearance.values()})==len(names)
    labels.append('Omni40')
    dirs.append(V/'score_omni40')
    assert PINS['Omni40']['sha256']==sha(dirs[-1]/'summary.json')
    loaded = [pair.load(path) for path in dirs]
    for report,signature,inputs,quality,rows in loaded:
        assert signature==loaded[0][1] and report['frozen']==loaded[0][0]['frozen']
        assert report['source']==SCORE_PIN and report['protocol']==loaded[0][0]['protocol']
        for x,y in zip(loaded[0][2],inputs):
            assert all(x['images'][k]==y['images'][k] for k in ('real','legacy'))
    allrows=[r[-1] for r in loaded]
    groups={}
    for units in zip(*allrows):
        r=units[0]
        assert all(all(x[k]==r[k] for k in ('raw','pair','actor','n')) for x in units)
        for k in ('residual','mae'):
            assert all(x[k][:2]==r[k][:2] for x in units)
        row={k:r[k] for k in ('raw','pair','actor','n')}
        for k in ('residual','mae','px'):
            if r[k] is None:assert all(x[k] is None for x in units);row[k]=None
            else:row[k]=[r[k][0]]+[x[k][-1] for x in units]
        actor=r['actor'];grp='static' if actor=='static' else 'vehicle'
        for key in {grp,grp+'_'+r['pair'],actor}|({'without_a19'} if actor!='a19' and grp=='vehicle' else set()):
            groups.setdefault(key,[]).append(row)
    out={}
    for tag,rows in sorted(groups.items()):
        q={k:np.array([r[k] for r in rows]).mean(0).tolist() for k in ('mae','residual')}
        tests=[r['px'] for r in rows if r['px'] is not None];ok=[a for a in tests if all(x is not None for x in a)]
        out[tag]=dict(samples=len(rows),points=sum(r['n'] for r in rows),**q,eligible=len(tests),common=len(ok),
            success=[sum(x[i] is not None for x in tests) for i in range(len(labels)+1)],
            px=np.mean(ok,0).tolist() if ok else None,p95=np.percentile(ok,95,axis=0).tolist() if ok else None)
    v=out['vehicle']
    assert v['samples']==54 and v['eligible']==48 and v['success'][:3]==[46,17,17]
    visual={cam:{key:[a[0]['visual'][cam][key]['mean'][-1] for a in loaded] for key in pair.METRICS} for cam in ['all',*s.m.CAM.values()]}
    pairs = [(k,k+'+') for k in names]
    pairs += [(i+tag,j+tag) for i,j in combinations(names,2) for tag in ('','+')]
    pairs += [(k,'Omni40') for k in labels[:-1]]
    vs=['real']+labels
    differences={}
    for a,b in pairs:
        i,j=map(vs.index,[a,b])
        qa=loaded[i-1][3];qb=loaded[j-1][3]
        key=a+' to '+b
        block=differences[key]=dict(visual={},groups={})
        for what in pair.METRICS:
            block['visual'][what]=s.difference(qa,np.array([[x[what][-1],y[what][-1]] for x,y in zip(qa,qb)]))
        for tag in ('vehicle','static','vehicle_FR','vehicle_LF','without_a19','a3'):
            units=groups.get(tag)
            if not units:continue
            q=block['groups'][tag]={}
            for metric in ['residual','mae','px']:
                raw=[r for r in units if r[metric] is not None and (metric!='px' or all(r[metric][t] is not None for t in (0,i,j)))]
                if not raw:continue
                v=np.array([[r[metric][t] for t in (i,j)] for r in raw])
                q[metric]=dict(s.difference(raw,v),p95=np.percentile(v,95,axis=0).tolist())
    result=dict(labels=vs,visual_labels=labels,groups=out,differences=differences,visual=visual,appearance=appearance,
        source=sha(Path(__file__)),scores=[dict(dir=str(d),sha256=sha(d/'summary.json')) for d in dirs],
        actor_equal={k:a[0]['actor_equal'] for k,a in zip(labels,loaded)},protocol=loaded[0][0]['protocol'],intersection='Includes real, OmniRe and every raw and corrected image for all-method registration. Each pair uses real plus that pair.',
        fit='39 held-out times for S1. OmniRe-noSMPL 40K trained on all 199 times. Plus sign is an appearance fit on 160 training times only.')
    return result


def selftest():
    result = run(NAMES[:2])
    # Restrict the archived full comparison to exactly the shared methods.
    rename = {'real':'real','A5K':'A','A5K+':'A+','D5K':'D','D5K+':'D+','Omni40':'Omni40'}
    for camera,metrics in result['visual'].items():
        for key,values in metrics.items():
            old = PRIOR['visual'][camera][key]
            assert values==[old[PRIOR['visual_labels'].index(rename[n])] for n in result['visual_labels']]
    for name,group in result['groups'].items():
        old = PRIOR['groups'][name]
        assert all(group[key]==old[key] for key in ('samples','points','eligible'))
        for key in ('mae','residual','success'):
            assert group[key]==[old[key][PRIOR['labels'].index(rename[n])] for n in result['labels']]
    count = 0
    for key,diff in result['differences'].items():
        left,right = key.split(' to ')
        archived = rename[left]+' to '+rename[right]
        if archived in PRIOR['differences']:
            assert diff==PRIOR['differences'][archived],key
            count += 1
    assert count>=6
    save(HERE/'visual_5k_check.json',dict(source=sha(__file__),prior=sha(S/'records/visual.json'),
        labels=result['visual_labels'], psnr=result['visual']['all']['psnr'],
        scores=result['scores'],exact_visual=True,exact_common_pairs=count,groups=len(result['groups']),
        validated_fields=['samples','points','eligible','mae','residual','success'],
        scope='Recomputed the A5K, D5K, OmniRe 40K subset from original CPU score files. No 10K/15K inputs.'))
    print('verified previous outputs',count,result['visual']['all']['psnr'])


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--self-test',action='store_true')
    if parser.parse_args().self_test:
        selftest()
    else:
        result = run()
        (A/'records').mkdir(exist_ok=True)
        save(A/'records/visual.json',result)
        print(result['visual_labels'],result['visual']['all']['psnr'],result['groups']['vehicle'])
