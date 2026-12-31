"""Read-only, matched-key aggregation of the light probe records."""
import hashlib,sys,json,math,statistics
from pathlib import Path
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H))
from compare import compare,paired
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def j(f):return json.loads(f.read_bytes())
def dump(f,data):
    b=(json.dumps(data,allow_nan=False,sort_keys=True,ensure_ascii=False,separators=(',',':'))+'\n').encode()
    if '--verify' in sys.argv:assert f.read_bytes()==b
    else:f.write_bytes(b)
    print(f.name,len(b),sha(f))
def main():
    base=H.parent/'s1_mechanism_20261231'
    if not base.exists():base=H.parent/'diag'
    ref=j(base/'weight.json')
    w=ref['common14']
    assert len(w['counts'])==14 and sum(w['counts'].values())==2079
    local=j(H/'local.json')
    assert local['module']==sha(H/'localwarp.py') and local['source']==sha(H/'local_eval.py')
    assert len(local['rows'])==150 and len({(r['actor'],r['raw']) for r in local['rows']})==150
    result={};same={};datasets={}
    for kind,group in [('ramp','left_only'),('refit','left_only'),('refit','left_paired'),('angle','left_only')]:
        docs=sorted(H.glob(f'result_{kind}_{group}_*.json'))
        assert len(docs)==(4 if group=='left_only' else 5)
        rows=[];stats={}
        for f in docs:
            d=j(f)
            assert d['kind']==kind and d['group']==group and d['checkpoint']==ref['checkpoint']
            assert d['keys']==local['keys'] and d['scorer']==sha(H/'evaluate.py')
            assert d['reader']==sha(base/'score_probes.py')
            assert d['actor'] not in stats and all(r['actor']==d['actor'] for r in d['rows'])
            for name,h in d['source'].items():
                folder,filename=name.split('/')
                if folder=='s1_refinement_20261231':assert sha(H/filename)==h
                if folder=='s1_mechanism_20261231':assert sha(base/filename)==h
                assert same.setdefault(name,h)==h
            stats[d['actor']]=d['stats']
            full={r['raw'] for r in d['rows']}
            if kind!='ramp':
                for mode in ('inter','block'):
                    tests=[]
                    for s in d['stats']:
                        if s['mode']!=mode:continue
                        train,test=s['train'],s['test']
                        assert set(train)|set(test)==full and not set(train)&set(test)
                        assert len(train)+len(test)==len(full)
                        tests+=test
                        if kind=='refit':assert 0<s['budget']==s['candidates']//4
                    assert sorted(tests)==sorted(full)
            else:
                passes=d['stats']['passes']
                assert [t['name'] for t in passes]==['soft','p2','p4','p6','tied']
                assert len({(t['n'],t['k']) for t in passes})==1 and passes[0]['k']==passes[0]['n']//4
                assert all(x['changed_u8']==0 for x in (passes[0],passes[-1]))
                extra=j(H/f"result_more_left_only_{d['actor']}.json")
                assert extra['keys']==local['keys'] and extra['checkpoint']==ref['checkpoint']
                assert extra['scorer']==sha(H/'eval_small.py')
                assert extra['order']==['clone_32','small_32'] and len(extra['rows'])==len(d['rows'])
                assert extra['source']['s1_refinement_20261231/small_step.py']==sha(H/'small_step.py')
                for given,other in zip(d['rows'],extra['rows']):
                    assert (given['actor'],given['raw'])==(other['actor'],other['raw'])
                    for metric in ('lp','psnr'):
                        assert given[metric]['native']==other[metric]['native']
                        given[metric].update(other[metric])
            rows.extend(d['rows'])
        assert len(rows)==75 and {(r['actor'],r['raw']) for r in rows}=={(r['actor'],r['raw']) for r in local['rows'] if r['group']==group}
        for r in rows:
            assert r['error']<2.e-6
            key=r['actor'],r['raw']
            assert datasets.setdefault(key,(r['lp']['native'],r['psnr']['native'],r['pixels'],r['omni']))==(r['lp']['native'],r['psnr']['native'],r['pixels'],r['omni'])
        m=compare(rows,w['counts'],w['gap'])
        m['stats']=stats
        if kind=='ramp':
            pairs=[('soft_32','tied_32'),('soft_16','tied_16'),('soft_32','p6_cold32'),('p2_warm','p2_cold16'),('p4_warm','p4_cold24'),
                   ('p6_warm','p6_cold32'),('p6_warm','p6_cold8'),('soft_32','native'),('p6_cold32','native')]
            pairs.extend([('soft_32','clone_32'),('soft_32','small_32'),('small_32','clone_32'),('clone_32','native')])
            m['preserve']=dict(body_pixels=sum(r['pixels'] for r in rows),added=sum(s['passes'][0]['k'] for s in stats.values()),
                rgb_max=max(s['passes'][0]['max_rgb_error'] for s in stats.values()),weight_max=max(s['passes'][0]['max_sum_error'] for s in stats.values()),
                channel_changes=sum(int(s['passes'][0]['changed_u8']) for s in stats.values()))
        else:
            templates=[('robust','cross'),('robust','energy'),('cross','large'),('cross','energy'),('cross','dc'),('gated','robust'),('robust','large'),('robust','dc')] if kind=='refit' else [('view','time'),('view','dc'),('time','dc')]
            pairs=[(mode+'_'+a,mode+'_'+b) for a,b in templates for mode in ('inter','block')]
            if kind=='angle':
                for mode in ('inter','block'):
                    key=mode+'_dc'
                    assert m['lp'][key]==result['refit_left_only']['lp'][key]
                m['min_corr']=min(s['cosine_time'] for v in stats.values() for s in v)
                m['median_corr']=statistics.median(s['cosine_time'] for v in stats.values() for s in v)
        m['comparison']={a+'-'+b:paired(rows,a,b) for a,b in pairs}
        result[kind+'_'+group]=m
    assert len(datasets)==150
    result['local']=local['summary']
    result['denominator']=w['gap']
    result['weight']=w['counts']
    dump(H/'results.json',result)
    files=[*H.glob('result_*.json'),H/'local.json',H/'results.json',H/'view.html',H/'illustrations.json',*H.glob('*.py')]
    dump(H/'proof.json',dict(checkpoint=ref['checkpoint'],source= same,
         files={f.name:sha(f) for f in files},prior=sha(base/'weight.json'),style=sha(base/'report.html'),training_steps=0))
if __name__=='__main__':main()
