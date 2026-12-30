"""Build a light reproducible record and dark, offline HTML for scene 065."""
import json,sys,os,argparse,hashlib,math,shutil
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
from child597 import J,sha,read,write,LOCK,A
from check_steps import check
E=here/'evaluation'
B=here.parent/'s1_vehicle_policy_20261230/benchmark'
U=J.parent/'s1_vehicle_b6_20261229'
NAMES={'L10':'B0','K10':'B1','P10':'B2','Q10':'B1+B2','U10':'原版 B6','V10':'逐车保护','U15':'原版 B6','F10':'全量 B6','F25':'全量 B6','Omni40':'OmniRe'}
def add(tag):
    source=E/(tag+'_597.json')
    score=read(source)
    evidence=score['evidence']
    assert score['status']=='PASS' and score['available']==597 and score['missing']==0
    assert score['script']==sha(here/'full_eval.py') and score['label']==tag+'_597'
    assert evidence['training_views']==(597 if tag[0] in 'FO' else 480)
    assert evidence['source_manifest']==sha(J/tag/'manifest.json')
    manifest=read(J/tag/'manifest.json')
    assert manifest['checkpoint']==evidence['checkpoint'] and manifest['optimizer_updates']==0
    assert manifest['step']==evidence['step'] and manifest['resolution']==[960,640]
    assert len(score['images'])==597 and len(score['vehicles'])==2258
    out=dict(name=NAMES[tag],step=manifest['step'],train=evidence['training_views'],checkpoint=manifest['checkpoint'],
       sha256=sha(source),manifest=evidence['source_manifest'],support=score['support_sha'],split={})
    for k,v in score['summary'].items():
        assert v['available']==v['expected']==v['whole']['n'] and not v['missing']
        a=v['vehicle']
        assert a['equal_actors']['n']==15 and a['absent']==['a18']
        out['split'][k]=dict(image=v['whole'],car=a['equal_actors'],black=a['by_actor']['a3'],
            cameras=v['per_camera'],actors={name:stats for name,stats in a['by_actor'].items() if stats['n']},
            tiny=v['under128']['by_actor']['a18'],observations=a['views']['n'])
    assert out['split']['all_597']['observations']==1935
    assert out['split']['all_597']['black']['n']==204
    out['black079']={v['camera']:v for v in score['vehicles'] if v['raw']==79 and v['actor']=='a3'}
    assert len(out['black079'])==2
    if tag in ('U10','V10','Omni40'):
        old=read(E/(tag+'_117.json'))
        assert evidence['checkpoint']==old['evidence']['checkpoint']
        old=old['summary']['historical_117']
        for k in ('psnr','ssim_y','lpips'):
            assert abs(old['whole'][k]-out['split']['historical_117']['image'][k])<2e-5
            assert abs(old['vehicle']['equal_actors'][k]-out['split']['historical_117']['car'][k])<2e-5
    if tag[0] in 'UVF':
        p=A/('dense_'+tag+'.json')
        d=read(p)
        assert d['manifest_sha256']==sha(J.parent/A.name/tag/'manifest.json')
        assert d['checkpoint']==out['checkpoint'] and d['views']==597 and d['updates']==0 and d['status']=='PASS'
        assert all(sha(A/name)==pin for name,pin in d['pins'].items())
        out['dense_sha256']=sha(p)
        out['dense']={x+'.'+y:d['regions'][x][y] for x,y in [
          ('front','repair'),('front','repair_and_proxy'),('front','body_proxy'),('right','body_proxy'),
          ('raw079','repair'),('raw079','body_proxy'),('affected_train','repair'),('affected_held','repair')]}
        out['depth']={k:d['paired_depth'][k] for k in ('all','black','raw079')}
        assert d['paired_depth']['source']==sha(A/'paired_depth.py')
        assert out['dense']['front.repair']['views']==27 and out['dense']['front.repair']['n']==80429
    elif tag=='Omni40':
        geo=read(B/'U10.json')['geometry']['rows']
        h=[x for x in geo if x['name']=='079_FR_a3'][0]
        def g(rs):
            return dict(n=sum(x['n'] for x in rs),both=sum(x['good'][1] for x in rs))
        out['depth']=dict(all=g(geo),black=g([x for x in geo if x['actor']=='a3']),raw079=g([h]))
        assert out['depth']['all']=={'n':6359,'both':5023} and out['depth']['raw079']=={'n':313,'both':263}
    if tag[0] in 'UVFO':
        p=E/('region_'+tag+'.json')
        r=read(p)
        assert r['images']==out['manifest'] and r['source']==sha(here/'region597.py')
        assert r['checkpoint']==out['checkpoint'] and r['views']==27 and r['all']['pixels']==80429
        out['repair']={k:r[k] for k in ('all','independent_proxy','raw079','historical_480','historical_117','support')}
        out['region_sha256']=sha(p)
    if tag[0] not in 'FO' and tag!='U15':
        r=read(B/(tag+'.json'))['geometry']['rows']
        dept=dict(n=sum(x['n'] for x in r),both=sum(x['good'][0] for x in r))
        if 'depth' in out:
            assert out['depth']['all']['both']==dept['both']
        else:
            out['depth']=dict(all=dept,raw079=next(dict(n=v['n'],both=v['good'][0]) for v in r if v['name']=='079_FR_a3'))
    if tag in ('U10','F10','F25','Omni40'):
        frame_data=read(B/'U10.json')['geometry']['rows']
        groups={}
        for x in frame_data:
            name=x['actor']
            group=groups.setdefault(name,dict(n=0,both=0))
            group['n']+=x['n']
            group['both']+=x['good'][1] if tag=='Omni40' else d['paired_depth']['rows'][x['name']]['both']
        assert sum(g['n'] for g in groups.values())==6359 and sum(g['both'] for g in groups.values())==out['depth']['all']['both']
        out['depth']['by_actor']=groups
    return out
def counts(p):
    assert p['status']=='PASS'
    return {k:p[k] for k in ['through','complete','updates','cycles','partial_cycle','rgb_480','rgb_960','former_holdout_draws',
            'sample_sha256','cuda_seconds','views','replay_cuda_seconds','replay_updates','stages']}
def record(tags,fit):
    models={tag:add(tag) for tag in tags}
    assert len({v['support'] for v in models.values()})==1
    assert len({v['repair']['support'] for v in models.values() if 'repair' in v})<=1
    repair=read(A/'verified_repair.json')
    result=dict(scene='065',scope='physical-view reconstruction, 199 times, 3 cameras, 960x640, native RGB',
        evaluation=sha(here/'full_eval.py'),code=sha(__file__),training=sha(LOCK),models=models,
        protocol=read(E/(tags[0]+'_597.json'))['protocol'],
        mask=dict(all=repair['all'],changed=repair['changed'],raw079=repair['rows'][79],source=sha(A/'verified_repair.json')),
        paused=read(U/'scale_z/15000/receipt.json')['sha256'])
    if 'F10' in tags:
        goal='25000' if 'F25' in tags else '10000'
        gate=read(fit/'gate.json')
        pilot=Path(gate['pilot'])
        test=read(pilot/'pass.json')
        assert sha(pilot/'pass.json')==gate['gate'] and test['hardware']==gate['hardware']
        assert test['verification']==check(pilot,'test_SH')
        result.update(hardware=gate['hardware'],pilot=counts(test['verification']),fit=counts(check(fit,goal)))
        for t in ('F10','F25'):
            if t not in tags:continue
            proof=read(fit/(t+'.json'))
            assert proof['updates']==0 and proof['status']=='PASS'
            assert proof['checkpoint']==models[t]['checkpoint']==result['fit']['stages'][t[1:]+'000']['checkpoint_sha256']
            models[t]['actors']=proof['actors']
    return result
def encode(data):
    return json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':'),sort_keys=True)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--tags',nargs='+',choices=NAMES,default=list(NAMES))
    parser.add_argument('--fit',default='fit1')
    parser.add_argument('--write',action='store_true')
    p=parser.parse_args()
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and __debug__ and J.resolve()==J
    for x in [here,J,Path('/')]:assert shutil.disk_usage(x).free>=10**10
    data=record(p.tags,J/p.fit)
    for tag,m in data['models'].items():
        d=m['split']['all_597']
        print(tag,*[round(t[k],6) for t in [d['image'],d['car'],d['black']] for k in ('psnr','ssim_y','lpips')],m['depth']['all']['both'])
    if p.write:
        assert p.tags==list(NAMES) and data['fit']['complete']
        root=J/'review'
        root.mkdir(exist_ok=True)
        text=encode(data)
        assert len(text)<400000
        html=(here/'overview.html').read_text().replace('__RECORD__',text.replace('</','<\\/'))
        for name,blob in [('results.json',text+'\n'),('index.html',html)]:
            f=root/name
            tmp=f.with_suffix('.part')
            tmp.write_text(blob)
            tmp.replace(f)
            print(f,sha(f))
if __name__=='__main__':main()
