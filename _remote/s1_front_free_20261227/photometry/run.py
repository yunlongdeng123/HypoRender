"""CPU calibration and matched held-out comparisons for the front-static intervention."""
from pathlib import Path
import argparse,os,subprocess,sys
from itertools import combinations
sys.dont_write_bytecode=True
os.environ.update(CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',
                  OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
HERE=Path(__file__).resolve().parent
SCALE=HERE.parents[1]/'s1_d_scale_20261227'
sys.path.insert(0,str(SCALE))
from colors import evaluate_views as ev,post,capture
from colors.evaluate_views import s,pair,V,W,SCORE_PIN,PINS,read,save,sha,np
import cv2
cv2.setNumThreads(1)
OLD=SCALE/'records/visual.json'
G=W/HERE.parent.name
assert __debug__ and sha(OLD)=='92ccaf882ba68b11f0bde92f9a3a57e3011e9f18fee458d5ea81470ee39c6614'
assert sha(ev.__file__)=='21f494cb3dfee7a4ce711bc43488d2284b31b285280cc530734af61ae135c60c'
assert sha(post.__file__)=='57666ed36c1a9fe1938bcf8784ad51dd6b1e3264078ae36fe04a464a63401082'
assert sha(capture.__file__)=='c68341014f50147e5af2d7cf0a919554c340c07cd8167c26f8b018c96fdf967a'
BASE=read(OLD)
FROZEN=dict(zip(BASE['visual_labels'],BASE['scores']))
STAGES={'F10':10000,'F15':15000}
capture.STEPS.update(STAGES)
assert post.STEPS is capture.STEPS


def folders(name):
    if not name.startswith('F'):
        return ev.folders(name)
    arm=name[:-1]
    assert arm in STAGES
    root=G/arm
    return root/'score_pred',root/'score_color',root/'appearance'


def process(arm):
    raw,color,app=folders(arm+'K')
    job=raw.parent/'job'
    stage=read(app/'stage.json')
    assert stage['checkpoint']==read(job/'complete.json')['sha256']
    assert stage['step']==STAGES[arm] and stage['capture_sha']==sha(app/'capture.json')
    assert stage['source']==sha(capture.__file__)
    if not (app/'metrics.json').is_file():
        post.run(app)
    for src,dst in [(job/'holdout/pred',raw),(app/'pred',color)]:
        if not (dst/'summary.json').is_file():
            subprocess.run([sys.executable,'-Bu',s.__file__,str(src),str(dst)],check=True)
        for row in read(dst/'native.json'):
            path=src/f"{row['raw']:03}_{row['camera']}.png"
            assert sha(path)==row['sha256']
    ev.check_output(arm+'K',raw,color,app)


def coverage(units,i,j):
    buckets=dict(both=0,baseline_only=0,trial_only=0,neither=0,real_and_both=0)
    for x in units:
        v=x['px']
        if v is None:
            continue
        ok=v[i] is not None,v[j] is not None
        buckets[{(True,True):'both',(True,False):'baseline_only',(False,True):'trial_only',(False,False):'neither'}[ok]]+=1
        buckets['real_and_both']+=int(all(ok) and v[0] is not None)
    return buckets


def compare(names,*,probe=False):
    dirs,labels,appearance=[],[],{}
    for name in names:
        raw,color,app=folders(name)
        appearance[name]=ev.check_output(name,raw,color,app)
        for label,directory in ((name,raw),(name+'+',color)):
            if not name.startswith('F'):
                assert sha(directory/'summary.json')==FROZEN[label]['sha256']
            labels.append(label)
            dirs.append(directory)
    assert len({v['checkpoint'] for v in appearance.values()})==len(names)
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
    assert v['samples']==54 and v['eligible']==48 and v['success'][0]==46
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
        if (a[0]=='D' and b[0]=='F' and a[1:]==b[1:]) or (probe and key=='D10K+ to D15K+'):
            block['per_camera']={}
            for c in s.m.CAM.values():
                frames=[(x,y) for x,y in zip(qa,qb) if x['camera']==c]
                assert len(frames)==39
                block['per_camera'][c]={k:s.difference([x for x,y in frames],np.array([[x[k][-1],y[k][-1]] for x,y in frames])) for k in pair.METRICS}
            block['coverage']={key:coverage(groups[key],i,j) for key in ('vehicle','vehicle_LF','vehicle_FR','without_a19')}
        for tag in ('vehicle','static','vehicle_FR','vehicle_LF','without_a19','a3','static_LF','static_FR','a7','a11'):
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


def self_test():
    # Work in memory from the actual D10 capture. No new PNGs, fit files or scores.
    app=folders('D10K')[2]
    proof=read(app/'capture.json')
    assert sha(app/'capture.json')==read(app/'stage.json')['capture_sha']
    data=[post.fit.unpack(app/(c+'.npz'),k,proof) for k,c in enumerate(post.CAMS)]
    heads,grid,_=post.fit.solve(data)
    assert sha(app/'supported.npz')==read(app/'fit.json')['models']['supported']
    with np.load(app/'supported.npz',allow_pickle=False) as ref:
        assert np.array_equal(heads,ref['response']) and np.array_equal(grid,ref['grid'])
    views=capture.cap.views()
    checked=0
    for i in (4,49,114,194):
        for k,c in enumerate(post.CAMS):
            stem=f'{i:03}_{c}'
            x,t=post.physical_layers(app,stem,proof['files'][stem+'.npz'],None)
            y=post.apply(views[i,c],x,t,grid,heads[k])
            assert np.array_equal(np.rint(y.clip(0,1)*255).astype('B'),cv2.imread(str(app/'pred'/(stem+'.png')),-1)[:,:,::-1])
            checked+=1
    result=compare(('D5K','D10K','D15K'),probe=True)
    diag=result['differences']['D10K+ to D15K+']
    assert diag['coverage']['vehicle']==dict(both=24,baseline_only=0,trial_only=9,neither=15,real_and_both=23)
    assert diag['coverage']['vehicle_FR']['trial_only']==9
    for cam,metrics in diag['per_camera'].items():
        for k,change in metrics.items():
            assert change['n']==39
            expected=[BASE['visual'][cam][k][BASE['visual_labels'].index(n)] for n in ('D10K+','D15K+')]
            np.testing.assert_allclose(change['mean'],expected,atol=1e-10,rtol=0)
    for cam,metrics in result['visual'].items():
        for key,values in metrics.items():
            assert values==[BASE['visual'][cam][key][BASE['visual_labels'].index(n)] for n in result['visual_labels']]
    for name,group in result['groups'].items():
        prior=BASE['groups'][name]
        for key in ('mae','residual','success'):
            assert group[key]==[prior[key][BASE['labels'].index(n)] for n in result['labels']]
    for name,change in result['differences'].items():
        prior=BASE['differences'][name]
        assert change['visual']==prior['visual']
        assert all(change['groups'][k]==v for k,v in prior['groups'].items())
    save(HERE/'self_test.json',dict(source=sha(__file__),old=sha(OLD),score=SCORE_PIN,
         reference_scores=result['scores'],exact_D10K_parameters=True,exact_D10K_images=checked,
         labels=result['visual_labels'],psnr=result['visual']['all']['psnr'],
         registration_probe=diag['coverage']['vehicle'], per_camera_probe=sorted(diag['per_camera']),
         matched_groups=len(result['groups']),equal_paired_comparisons=len(result['differences']),
         scope='CPU D10K refit and held image samples, D5K/D10K/D15K and OmniRe score reaggregation. No F training or F scores.'))
    print('verified D10K calibration',checked,'images and',len(result['differences']),'paired comparisons')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('arm',choices=tuple(STAGES),nargs='?')
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    if args.self_test:
        assert args.arm is None
        self_test()
    else:
        if not args.arm:
            parser.error('provide F10, F15 or --self-test')
        process(args.arm)
        baseline='D'+args.arm[1:]+'K'
        trial=args.arm+'K'
        names=['D5K','D10K']+(['D15K'] if args.arm=='F15' else [])+[trial]
        result=compare(names)
        result['primary_pairs']=[baseline+suffix+' to '+trial+suffix for suffix in ('','+')]
        result['scale_reference_sha']=sha(OLD)
        target=HERE/f'visual_{args.arm}.json'
        save(target,result)
        print(target,result['visual_labels'],result['visual']['all']['psnr'],result['groups']['vehicle'])
