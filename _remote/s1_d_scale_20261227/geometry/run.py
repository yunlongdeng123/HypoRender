"""CPU-only held-out evaluation of A5K, D5K, D10K, D15K in order.

Use 'check' to replay the original A/D checkpoints, 'all' to publish.
The first two entries stay fixed. Pair metrics always recompute the
pair intersection, independently of changes in the four-way intersection.
"""
import os,sys,contextlib,io
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.dont_write_bytecode=True
import evaluate_road as road, deletion, crossroad
from inputs import HERE,OLD,G,REC,NAMES,sha,read,m,cv2
PINS={'road':'ab3e65515c025e5933afe716ffff82eb8d09bc89f3cb5c181d8fc8c29654a3bc',
      'deletion':'719278e40fff83e125aba084de2a090590b7ca0233cd3b81e28e8bde568b45a6',
      'crossroad':'599bb5c5d7667ce07c5ce097b8309d4f8c5e6749b7ac7bbe147c72e89c449056'}

def verify_baselines(result):
    old={}
    for k,h in PINS.items():
        p=OLD/'records'/(k+'.json')
        assert sha(p)==h
        old[k]=read(p)
    oldroad=old['road']
    new=result['road']
    count=0
    def same(a,b):
        nonlocal count
        assert a==b,(a,b)
        count+=1
    for name in NAMES[:2]:
        same(new['audit'][name],oldroad['audit'][name])
        same(new['mass'][name],oldroad['mass'][name])
        for key in ('dual','close'):
            same(new['actors']['by_method'][name][key],oldroad['actors']['by_method'][name][key])
    # Only the old AD pair and own-prediction denominators are invariant to
    # replacing B,C,E with D10K,D15K. The all-high masks can change.
    def rows(x):
        out=dict(x['groups'])
        for group,times in x['by_raw'].items():
            out.update({(group,i):r for i,r in times.items()})
        return out
    prev=rows(oldroad)
    for k,block in rows(new).items():
        a=prev[k]
        same(block['n'],a['n'])
        same(block['paired']['AD'],a['paired']['AD'])
        for name in NAMES[:2]:
            for metric,v in block['by_method'][name].items():
                if metric!='all_high_mae':
                    same(v,a['by_method'][name][metric])
    def delrows(x):
        return [*x['by_raw'],*(x['summary'][k] for k in ('front','right','late'))]
    for p,q in zip(delrows(result['deletion']),delrows(old['deletion'])):
        for k in ('core','supported','raw','group'):
            same(p.get(k),q.get(k))
        for name in NAMES[:2]:
            same(p['by_method'][name],q['by_method'][name])
    def crossrows(x):
        return {**{str(k):v for k,v in x['raw'].items()},'all':x['all'],'inside_both':x['inside_both']}
    previous=crossrows(old['crossroad'])
    for k,p in crossrows(result['crossroad']).items():
        q=previous[k]
        same(p['n'],q['n'])
        same(p['pairs']['AD'],q['pairs']['AD'])
        for n in NAMES[:2]:
            for key in ('covered','both_ok','near_50','rgb_mae','rgb_residual'):
                same(p['by_method'][n][key],q['by_method'][n][key])
    return count

def run(mode):
    assert mode in ('all','check')
    write=mode=='all'
    names=NAMES if write else NAMES[:2]
    # Avoid printing historical slot names from the two-run helper.
    with contextlib.redirect_stdout(io.StringIO()):
        result=dict(road=road.run(names),deletion=deletion.run(names,write),crossroad=crossroad.run(names))
    checks=verify_baselines(result)
    sources={p.name:sha(p) for p in sorted(HERE.glob('*.py'))}
    proof=dict(mode=mode,labels=list(names),source=sources,pins=PINS,
               baseline_equalities=checks,inputs=result['road']['inputs'],
               right_pair=result['road']['groups']['right']['paired'],
               cross_pair=result['crossroad']['inside_both']['pairs'],
               status='PASS')
    if write:
        figs={}
        for i in (69,79,84,94,194):
            p=G/'figures'/f'road{i:03}.png'
            assert cv2.imread(str(p),-1).shape==(320*len(names),480*3,3)
            figs[p.name]=sha(p)
        REC.mkdir(parents=True,exist_ok=True)
        for name,obj in result.items():
            assert obj['labels']==list(names)
            obj['source_files']=sources
            m.save(REC/(name+'.json'),obj)
        proof['figures']=figs
        proof['records']={name:sha(REC/(name+'.json')) for name in result}
        m.save(REC/'geometry.json',proof)
    else:
        m.save(HERE/'check.json',proof)
    print('PASS',mode,checks,'baseline checks',names)
    print('road',proof['right_pair'])
    print('FR',proof['cross_pair'])
if __name__=='__main__':
    assert len(sys.argv)==2
    run(sys.argv[1])
