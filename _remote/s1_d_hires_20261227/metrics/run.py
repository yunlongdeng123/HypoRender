"""Held-out matched CPU evaluation, single-thread, read-only historical inputs.
Run with drivingeditor Python: run.py check | H15. No training checkpoints loaded.
"""
import sys,os,time,io,contextlib,runpy,hashlib,json,tempfile,resource
from pathlib import Path
tic=time.monotonic()
assert __debug__
sys.dont_write_bytecode=True
os.environ['CUDA_VISIBLE_DEVICES']=''
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
HERE=Path(__file__).resolve().parent
A=HERE.parent
OLD=A.parent/'s1_d_scale_20261227'
GEO=OLD/'geometry'
W=Path('/root/autodl-tmp/_wsjob')
WORK=W/A.name
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_bytes())
def save(f,obj):
    tmp=f.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(obj,allow_nan=False,indent=1)+'\n')
    tmp.replace(f)

def bind(stage,temp):
    test=stage=='check'
    src='15k'
    candidate='replay_D15' if test else stage
    names=('A','D',src,candidate)
    display=['A5','D5','D15K','replayed D15K' if test else stage]
    rec=temp/'records';rec.mkdir()
    sys.path.insert(0,str(GEO))
    import inputs as I
    assert Path(I.__file__).resolve()==GEO/'inputs.py'
    assert sha(A/'geometry/mass.py')==sha(GEO/'mass.py')
    I.NAMES=names
    I.ROOT[candidate]=I.ROOT[src] if test else WORK/src
    I.JOB[candidate]=I.ROOT[candidate]
    I.STEPS[candidate]=15000
    I.APP[candidate]=I.ROOT[candidate]/'appearance'
    I.REC=rec
    base_logs=I.logs
    base_verify=I.verify_inputs
    def logs(active):
        if not test or tuple(active)!=names:return base_logs(active)
        prep,rows=base_logs(names[:3])
        return prep,rows+[rows[-1]]
    def verify(active):
        assert tuple(active)==names
        info=base_verify(names[:3])
        # Both physical export folders preserve the original 15k tag. Use
        # independent absolute paths for their native verifier and alias only in RAM.
        native=(I.ROOT,I.JOB,I.APP)
        baseline=[mapping[src] for mapping in native]
        try:
            for mapping in native:mapping[src]=mapping[candidate]
            info[candidate]=base_verify(names[:3])[src]
        finally:
            for mapping,value in zip(native,baseline):mapping[src]=value
        man=read(I.JOB[candidate]/'job/holdout/manifest.json')
        assert man['name']==src and man['step']==I.STEPS[candidate]
        before,after=[read(I.JOB[n]/'job/complete.json') for n in (src,candidate)]
        for key in ('training_updates','parent_sha256','draws','updates','first','last'):
            assert after[key]==before[key],key
        assert before['first']==10001 and before['last']==15000
        if test:assert info[candidate]==info[src]
        else:
            assert info[candidate]['checkpoint']!=info[src]['checkpoint']
            assert (I.ROOT[candidate]/'job/formal_SH')==Path(after['checkpoint']).parent
        original=read(OLD/'records/road.json')['inputs']
        assert all(original[k]==info[k] for k in names[:3])
        return info
    I.logs=logs
    I.verify_inputs=verify
    # Preserve the frozen geometry arithmetic. Its only scratch writes go into this trial.
    import evaluate_road as road, deletion, crossroad
    road.HERE=temp
    deletion.G=temp
    for mod in (road,deletion,crossroad):
        assert Path(mod.__file__).resolve().parent==GEO and mod.NAMES==names
    return I,road,deletion,crossroad,names,display,rec

def main(stage):
    assert stage in ('check','H15')
    scratch=HERE if stage=='check' else WORK/'metrics'
    scratch.mkdir(exist_ok=True,parents=True)
    expected=read(HERE/'pins.json')
    assert all(sha(OLD/f)==h for f,h in expected.items())
    sources={p.name:sha(p) for p in HERE.glob('*.py')}
    with tempfile.TemporaryDirectory(prefix=stage+'_',dir=scratch) as dest:
        temp=Path(dest);fig=temp/'figures'
        I,road,deletion,crossroad,names,display,rec=bind(stage,temp)
        print('bound',stage,names,flush=True)
        result={}
        for name,mod in [('road',road),('deletion',deletion),('crossroad',crossroad)]:
            with contextlib.redirect_stdout(io.StringIO()):data=mod.run(names)
            assert data['labels']==list(names)
            data.update(source_files=sources,display_labels=display)
            save(rec/(name+'.json'),data)
            result[name]=read(rec/(name+'.json'))
            print('ok',name,round(time.monotonic()-tic,2),flush=True)
        check=runpy.run_path(str(GEO/'run.py'),run_name='historical_validation')['verify_baselines']
        validations=check(result)
        from layers import run
        data=run(fig);data['display_labels']=display
        save(rec/'layers.json',data)
        from tail import result as tail
        tail['display_labels']=display[1:]
        save(rec/'mass_tail.json',tail)
        print('ok','layers and mass tail',round(time.monotonic()-tic,2),flush=True)
        from pairing import analyze
        paired,count=analyze(rec,OLD,stage,names,display)
        save(rec/'paired.json',paired)
        figs={}
        for tag,raws in [('front',(69,79,84)),('road',(69,79,84,94,194))]:
            for raw in raws:
                p=fig/f'{tag}{raw:03}.png'
                img=I.cv2.imread(str(p),-1)
                assert img.shape==(320*len(names),480*3,3)
                if stage=='check':
                    import numpy as np
                    assert np.array_equal(img[640:960],img[960:1280])
                figs[p.name]=sha(p)
        assert len(figs)==8
        proof=dict(mode=stage,status='PASS',self_test_only=stage=='check',labels=names,display_labels=display,
            inputs=result['road']['inputs'],source_files=sources,pins=expected,
            original_AD_checks=validations,matched_checks=count,figures=figs,
            records={p.stem:sha(p) for p in rec.glob('*.json')},seconds=time.monotonic()-tic,
            max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        assert sources=={p.name:sha(p) for p in HERE.glob('*.py')}
        if stage=='check':
            proof.update(self_pair=paired['crossroad']['inside_both']['pair'],
                self_tail=paired['mass_tail']['disagreement']['common'],published_as_result=False)
            save(HERE/'check.json',proof)
        else:
            out=A/'records'/stage
            images=WORK/'figures'/stage
            for folder in (out,images):folder.mkdir(exist_ok=True,parents=True)
            for p in fig.glob('*.png'):os.replace(p,images/p.name)
            for p in rec.glob('*.json'):os.replace(p,out/p.name)
            assert all(sha(images/k)==h for k,h in figs.items())
            assert all(sha(out/(k+'.json'))==h for k,h in proof['records'].items())
            save(out/'geometry.json',proof)
        print('PASS',stage,validations,count,proof['seconds'],proof['max_rss_kib'],flush=True)

if __name__=='__main__':
    if len(sys.argv)!=2:raise SystemExit('run.py check | H15')
    main(sys.argv[1])

