"""Build the offline report from checksum-verified, compact records."""
from pathlib import Path
import json,hashlib,statistics,math,random,collections
base=Path(__file__).resolve().parent
def read(f):return json.loads((base/(f+'.json')).read_bytes())
def sha(f):return hashlib.sha256((base/f).read_bytes()).hexdigest()
def write(name,data): (base/name).write_text(json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n',encoding='utf8')
def q(x,f):
    t=sorted(x);i=(len(t)-1)*f
    return t[math.floor(i)]*(1-i%1)+t[math.ceil(i)]*(i%1) if t else None
def avg(x):return statistics.fmean(x) if x else None
def ci(pairs):
    groups=collections.defaultdict(list)
    for raw,d in pairs:groups[raw//10].append(d)
    n=len(groups)
    if n<=1:return None
    rng=random.Random(65)
    units=list(groups.values())
    res=[avg([x for b in rng.choices(units,k=n) for x in b]) for _ in range(3000)]
    return [avg([d for _,d in pairs]),q(res,.025),q(res,.975),n,len(pairs)]
def road(z,j):
    name=z['labels'][j]
    def at(label):return z['visible']['primary'][label]['inside_both']['by_method'][name]
    a=at('static');b=at('visible')
    ret=dict(static=a['both_ok'],covered=a['covered'],visible=b['both_ok'],gap=a['disagreement_m'])
    for k in ['front','right','late']:
        v=z['delete']['summary'][k];m=v['by_method'][name]
        ret[k]=dict(n=v['supported'],ok=m['strong_supported'],weak=m['weak'],core=v['core'],rate=m['hit_rate'],mae=m['own_mae_m'])
    return ret
def cases(k):
    z=read('cases/'+k)
    assert len(z['rows'])==54 and z['valid']==sum(r['px']!=None for r in z['rows'])
    return {r['name']:r for r in z['rows']}
def assemble():
    mp=read('map');demo=read('demo')
    ext=['Z'+str(i//1000) for i in range(10000,read('observed')['goal']+1,5000)]
    def scores(k,code):
        z=code.startswith('Z')
        file=('scale_z/views/records/' if z or k=='cross' else 'eval/records/')+k+'_'
        return read(file+(code[1:]+'000' if z else code+('_H' if k=='cross' else '')))
    order=['20000']+ext
    methods=['real','H15',*order,'Omni']
    samples={k:cases(k) for k in methods+['D05','I05','Z05']}
    keys=list(samples['real'])
    for k,z in samples.items():assert list(z)==keys
    valid=[n for n in keys if samples['real'][n]['usable']>=30]
    def common(methods):return [n for n in valid if all(samples[k][n]['px']!=None for k in methods)]
    old=common(['real','H15','20000','Omni'])
    inter=common(['real','H15','20000','Omni']+ext[-1:])
    joint=common(methods)
    assert len(old)==28
    assert len(valid)==48 and sum(samples['real'][k]['usable'] for k in valid)==6359
    stage={};stats={};rows={}
    for tag in order:
        v=scores('metrics',tag)
        rows[tag]={r['name']:r for r in v['rows'] if r['actor']!='static'}
        assert set(rows[tag])==set(keys)
        stats[tag]=v
        for n in keys:
            a=rows[tag][n]
            if n not in valid:continue
            for k,x in zip(('real','H15',tag,'Omni'),a['px']):
                c=samples[k][n]
                assert c['px']==x
                if k in ('H15',tag):
                    f=a['depth'][int(k==tag)]
                    c.update(good=f['good'],static=f['static'],mae=f['mae'],owned=f['id_ok'],side_mae_m=f['cameras'][1] if f['cameras'] is not None else None)
    for k in methods:
        v=stats.get(k,stats['20000'])
        idx=0 if k=='real' else 1 if k=='H15' else 3 if k=='Omni' else 2
        rec=samples[k]
        def group(units):
            m=[n for n in joint if n in units]
            x=[rec[n]['px'] for n in m]
            return dict(n=len(units),rays=sum(rec[n]['usable'] for n in units),success=sum(rec[n]['px'] is not None for n in units),
              good=sum(rec[n]['good'] for n in units) if k!='real' else None,under=sum(rec[n]['px'] is not None and rec[n]['px']<=2 for n in units),
              mean=avg(x),p95=q(x,.95),joint=len(x))
        g=group(valid)
        assert g['success']==v['groups']['all']['success'][idx]
        if idx:assert g['good']==v['groups']['all']['good'][idx-1]
        g['rgb']=avg([r['residual'][idx] for r in v['rows'] if r['actor']!='static'])
        g['bg']=v['static']['residual'][idx]
        cross=scores('cross',k if k in order else order[0])['summary']
        g['raw_mae']={l:s['mae'][idx] for l,s in cross.items()}
        g['rdiff']={l:s['residual'][idx] for l,s in cross.items()}
        assert abs(g['rdiff']['vehicles_all']-g['rgb'])<1e-6
        if k in ['H15',*order]:
            g['owned']=sum(rec[n]['owned'] for n in valid)
            g['paired']={}
            for prev in ['H15','20000','Omni',*ext]:
                if prev==k:continue
                pairs=common([k,prev])
                deltas=[(rec[n]['raw'],rec[n]['px']-samples[prev][n]['px']) for n in pairs]
                g['paired'][prev]=dict(n=len(pairs),mean=[avg([samples[v][n]['px'] for n in pairs]) for v in [prev,k]],
                    p95=[q([samples[v][n]['px'] for n in pairs],.95) for v in [prev,k]],
                    gained=sum(samples[prev][n]['px']==None and rec[n]['px']!=None for n in valid),
                    lost=sum(samples[prev][n]['px']!=None and rec[n]['px']==None for n in valid),ci=ci(deltas),
                    depth=ci([(rec[n]['raw'],(rec[n]['good']-samples[prev][n]['good'])/rec[n]['usable']) for n in valid]))
        g['groups']={l:group([n for n in valid if l in [rec[n]['pair'],rec[n]['actor']] or (l=='no19' and rec[n]['actor']!='a19')])
             for l in ['LF','FR','no19']+sorted(set(rec[n]['actor'] for n in valid))}
        if k not in ('real','Omni'):
            code=k if k in order else order[0]
            ix=int(k!='H15')
            pho=scores('photo',code)
            assert len(pho['views'])==117
            g['photo']={key:{m:t[ix] for m,t in val.items()} for key,val in pho['summary'].items()}
            g['road']=road(scores('road',code),ix)
            if ix:
                g['ci']={m:ci([(r['raw'],r[m][1]-r[m][0]) for r in pho['views']]) for m in ['psnr','ssim_y','lpips']}
                g['ci'].update(reg=ci([(rec[n]['raw'],rec[n]['px']-samples['H15'][n]['px']) for n in joint]),
                   residual=ci([(r['raw'],r['residual'][2]-r['residual'][1]) for r in v['rows'] if r['actor']!='static']),
                   depth=ci([(rec[n]['raw'],(rec[n]['good']-samples['H15'][n]['good'])/rec[n]['usable']) for n in valid]))
                g['changes']={m:v['groups']['all'][m] for m in ('nnew','nlost')}
        stage[k]=g
    i=read('init_eval/records/metrics')
    g=i['groups']['all'];probe=next(r for r in i['rows'] if r['name']=='044_LF_a11')['depth']
    init=dict(critical=probe,all=g,body=[r for r in i['body'] if r['raw']==44 and r['camera']=='CAM_FRONT_LEFT'][0],
       photo=read('init_eval/records/photo')['summary']['all'],road=[road(read('init_eval/records/road'),a) for a in (0,1)],static=i['static']['all'])
    for a,k in enumerate(['D05','I05']):
        c=samples[k];assert sum(c[n]['px']!=None for n in valid)==g['success'][a+1]
        for row in i['rows']:
            n=row['name']
            if n in valid:c[n]['good']=row['depth']['good'][a]
    m=read('coord/records/metrics')
    assert i['checkpoints'][0]==m['checkpoints'][0]
    p=m['groups']['all']
    z=dict(critical=next(r['depth'] for r in m['rows'] if r['name']=='044_LF_a11'),all=p,
        body=next(r for r in m['body'] if r['raw']==44 and r['camera']=='CAM_FRONT_LEFT'),
        photo=read('coord/records/photo')['summary']['all'],road=road(read('coord/records/road'),1),static=m['static']['all'])
    assert sum(v['px'] is not None for v in samples['Z05'].values())==p['success'][2]
    for r in m['rows']:
        if r['name'] in valid:samples['Z05'][r['name']]['good']=r['depth']['good'][1]
    names=('D05','I05','Z05')
    multi=joint
    joint=common(names)
    init['joint']=dict(n=len(joint),mean=[avg([samples[l][n]['px'] for n in joint]) for l in names],p95=[q([samples[l][n]['px'] for n in joint],.95) for l in names])
    init['z']=z
    init['dual']=read('coord/records/dual_reference')['results']
    for tag in ext:init['dual'][tag]=scores('road',tag)['dual_reference']['results']['trial']
    family={k:read('families/'+k) for k in ['D02','I02','Z02','D05','I05','Z05','D10','H14','H15']+['H20']+ext}
    guards={k:read('coord/guard/results/'+k)['summary'] for k in ['D05','I05','Z05','H20']+ext}
    matched={k:dict(mean=avg([samples[k][n]['px'] for n in inter]),p95=q([samples[k][n]['px'] for n in inter],.95)) for k in ['real','H15','20000','Omni']+ext[-1:]}
    v=dict(stage=stage,inter=multi,headline=matched,headline_n=len(inter),guards=guards,init=init,family=family,methods=methods,keys=keys,rows=samples,
        series=[mp['z_fit_from_raw0'],[row[2] for row in mp['map_xyz']]],demo=demo['measurements'],
        match=[mp['summary'][a+'_all']['median_px'] for a in ['early','all']])
    witness=read('coord/guard/gpu69')
    cross=read('coord/guard/road_common')['all890']
    assert len(witness['plot'])==386 and sum(i[0] and not i[1] and i[2] for i in witness['plot'])==160
    assert witness['proof']['optimizer_updates']==0 and witness['proof']['opacity_restored']
    gpu=witness['result']['static']['all']['by_method']['mute10']
    assert cross['Z05_drop_10']['both_pass']==gpu['both_ok']==821 and cross['Z05_drop_10']['both_covered']==gpu['covered']==824
    clearance=[read('coord/clearance/'+tag+'_score') for tag in ['Z05','Z10']]
    assert clearance[0]['complete'] and not clearance[1]['complete'] and not clearance[1]['stages'][-1]['proceed']
    assert clearance[0]['road']['static']['by_method']['guard']['both_ok']==821
    parts={}
    for tag in ext[1:]:
        n=int(tag[1:])*1000
        c,l,p=[read('coord/vehicle_depth/'+k+'_'+str(n)) for k in ['capture','layers','pose']]
        assert c['groups']['all']['full'][1]==stage[tag]['good']
        cv=read('coord/coverage/coverage_'+str(n))
        assert cv['trial_checkpoint']==read('observed')['stages'][tag]['archive']['sha256']
        cc={}
        for k in ('H15',tag):
            a=cv['results'][k];core=a['deletion_core']['all']
            dep=cv['deletion_depth']['H15' if k=='H15' else 'trial']
            assert core['n']==147253 and dep['old_common']['n']==dep['new_common']['n']==14068
            cc[k]=dict(tenth=core['lt10'],half=core['lt50'],low=a['frozen']['static']['both_covered'],
                old=dep['old_common']['passed'],new=dep['new_common']['passed'],correct=a['frozen']['static']['both_ok'])
        vehicles={}
        for name in ['all','a3','a7','a11','a17','a19']:
            r=c['groups'][name];t=l['groups'][name]
            assert r['n']==t['n'] and t['passes']['solo']==r['solo']
            vehicles[name]=dict(n=r['n'],solo=r['solo'],full=r['full'],omni=r['omni'],miss=r['solo_ok_mixed_fail'],
                swapped=p['groups'][name]['passed'] if name in p['groups'] else None,
                late=t['passes']['without_late'],near=t['passes']['without_near'],
                lost=t['lost']['n'],recovered_late=t['lost']['passes']['without_late'][1],gained=t['gain']['n'])
        parts[tag]=dict(vehicles=vehicles,coverage=cc[tag],base=cc['H15'],replay=[[t['all_flip'],t['solo_flip']] for t in l['replay']])
    v['layers']=parts
    v['omni']=read('scale_z/photo_omni/omni40')['summary']
    v.update(clear=clearance,rays=witness['plot'],road69=cross)
    return v
def build():
    v=assemble()
    write('summary.json',{k:v[k] for k in ('stage','inter','init','methods','headline','headline_n','guards','road69','clear','layers','omni')})
    v['text']=read('decision')
    v['evidence']=read('observed')
    html=(base/'report.html').read_text(encoding='utf8')
    assert html.count('__DATA__')==1
    html=html.replace('__DATA__',json.dumps(v,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<','\\u003c'))
    (base/'index.html').write_text(html,encoding='utf8')
if __name__=='__main__':build()
