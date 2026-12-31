"""Prevalence-weighted and actor-weighted summaries of additive LPIPS terms.
Run after attribution_maps.py and cohort_groups.py. Use --verify for read-only recheck.
"""
from pathlib import Path
import argparse,sys,json
from collections import Counter
SRC=Path(__file__).resolve()
sys.path.insert(0,str(SRC.parent))
from attribution_maps import OUT,ROOT,TAGS,CAMS,PIN,e,np,resources,save
import attribution_maps as maps
KEY='acf1ca15a1a808bb6f4486c3c18da0bdc943c91d1b2e2e04b14100cdf88f534f'
def key(row):return row['actor'],row['raw'],row['camera']
def raw_diff(row):return row['score'][0]-row['score'][2]
def load():
    path=ROOT/'cohort/keys.json'
    assert e.sha(path)==KEY
    keys={key(x):x for x in e.read(path)}
    idx=e.read(OUT/'manifest.json')
    h=idx['header']
    assert h['inputs']==PIN and h['script']==e.sha(maps.SRC)
    assert len(keys)==2079==sum(idx['views'].values())
    rows=[]
    for c in CAMS:
        p=OUT/(c+'.json');assert e.sha(p)==idx['files'][p.name]
        d=e.read(p);assert d['header']==h and len(d['rows'])==idx['views'][c]
        for r in d['rows']:
            assert r['camera']==c
            meta=keys[key(r)]
            assert 0<r['pixels']<=4*meta['pixels_480']
            rows.append(dict(r,**meta))
    assert len(rows)==len({key(r) for r in rows})==len(keys)
    return rows,h
def components(vals,details):
    score,reg,nearest,src,only=vals
    out=dict(lpips=float(score),area_response=reg.sum(0).tolist(),
             center_response=nearest.sum(0).tolist(),input_shapley=src.sum(1).tolist(),
             layers=reg.sum(1).tolist(),gt_exchange_only=only.tolist())
    for k in ('area_response','center_response','input_shapley','layers'):
        assert abs(float(score)-sum(out[k]))<2.e-6
    if details:out.update(layer_area=reg.tolist(),input_layer=src.tolist())
    return out
def describe(rows,balanced=False,detailed=False):
    count=Counter(r['actor'] for r in rows)
    weights=np.array([(1./len(count)/count[r['actor']]) if balanced else (1./len(rows)) for r in rows])
    assert abs(weights.sum()-1.)<1.e-12
    mean=lambda x:np.tensordot(weights,np.asarray(x),axes=([0],[0]))
    avg=lambda k:mean([r[k] for r in rows])
    vals=[avg(k) for k in ('score','region','centre','source','only')]
    report=dict(n=len(rows),actors=len(count),weight='actor' if balanced else 'view',
          body_pixels_960=float(avg('pixels')),mean_area_core_fraction=float(mean([r['inner']/r['pixels'] for r in rows])),
          with_core=sum(r['inner']>0 for r in rows),G10_worse_than_Omni=sum(raw_diff(r)>0 for r in rows),
          net_G10_minus_Omni=sum(map(raw_diff,rows)))
    for j,t in enumerate(TAGS):report[t]=components([v[j] for v in vals],False)
    for name,a,b in [('G10_minus_Omni',0,2),('G10_minus_S10',0,1),('S10_minus_Omni',1,2)]:
        report[name]=components([v[a]-v[b] for v in vals],detailed)
    return report
def listing(rows):
    result=[]
    total=sum(raw_diff(x) for x in rows)
    for r in rows:
        entry=dict(actor=r['actor'],raw=r['raw'],pixels_480=r['pixels_480'],score=r['score'],gap=raw_diff(r),
             core_fraction=r['inner']/r['pixels'],net_share=raw_diff(r)/total)
        for name,field,axis in [('source','input_shapley',1),('region','area_response',0),('region','layers',1)]:
            entry[field]=np.subtract(r[name][0],r[name][2]).sum(axis).tolist()
        result.append(entry)
    return result
def near(hard,paired):
    # Anchor each vehicle at the first transition below the front eligibility
    # threshold. Same vehicle and left camera in both windows. No extrapolation.
    result={}
    for n in (1,3,5,8):
        before=[];after=[]
        for a in sorted({x['actor'] for x in hard}):
            lo=[x for x in paired if x['actor']==a][-n:]
            hi=[x for x in hard if x['actor']==a][:n]
            assert len(lo)==len(hi)==n and hi[0]['raw']==lo[-1]['raw']+1
            assert list(range(lo[0]['raw'],hi[-1]['raw']+1))==[x['raw'] for x in lo+hi]
            before+=lo;after+=hi
        def view(rows):
            d=describe(rows)
            return dict(n=d['n'],speed=float(np.mean([x['speed_mps'] for x in rows])),
                    pixels_480=float(np.mean([x['pixels_480'] for x in rows])),
                    gap=d['G10_minus_Omni']['lpips'],source=d['G10_minus_Omni']['input_shapley'],
                    by_actor={a:float(np.mean([raw_diff(x) for x in rows if x['actor']==a]))
                           for a in sorted({x['actor'] for x in rows})})
        result[str(n)]=dict(before=view(before),after=view(after))
    return result
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--verify',action='store_true');a=parser.parse_args()
    resources()
    rows,header=load()
    hard=[r for r in rows if r['group']=='left_only']
    paired=[r for r in rows if r['group']=='left_paired']
    ids=sorted({r['actor'] for r in hard})
    fast=[r for r in rows if r['fast']]
    assert len(hard)==len(paired)==75 and len(ids)==4 and len(fast)==555
    assert abs(sum(map(raw_diff,hard))-6.444827687)<1.e-7
    groups={'left_only':hard,'left_paired':paired,'left_paired_same_actors':[r for r in paired if r['actor'] in ids],
            'fast_front':[r for r in rows if r['group']=='front'],'fast':fast,'fast_rest':[r for r in fast if r not in hard],
            'all':rows}
    summary={k:describe(v,detailed=True) for k,v in groups.items()}
    summary.update({name+'_actors_equal':describe(groups[name],True) for name in ('all','left_only','left_paired_same_actors')})
    for t in TAGS:
        assert abs(summary['all_actors_equal'][t]['lpips']-header['target'][t])<2e-6
    per_actor={t:describe([r for r in hard if r['actor']==t],detailed=True) for t in ids}
    for actor,d in per_actor.items():
        d['share']=d['net_G10_minus_Omni']/summary['left_only']['net_G10_minus_Omni']
    check=dict(samples=len(rows),paired_scores=len(rows)*3,max_official_error=max(r['ref_error'] for r in rows))
    for name in ['source','region','centre']:
        values=np.asarray([r[name] for r in rows]);lpips=np.asarray([r['score'] for r in rows])
        check[name+'_sum_max_error']=float(np.max(np.abs(values.sum((2,3))-lpips)))
        assert check[name+'_sum_max_error']<2.e-6
    data=dict(version='scene065.lpips_alex.attribution.v1',order=TAGS,cohort=KEY,manifest=e.sha(OUT/'manifest.json'),
         code=e.sha(SRC),header=header,checks=check,groups=summary,left_only_actors=per_actor,
         left_only_rows=listing(hard),transition=near(hard,paired),
         definitions=[
            'The 2079 eligible physical views of the 14 shared tracks use their original valid crops and LPIPS Alex v0.1, with both RGB images set to grey 128 outside the same body. One original forward pass per model, with read-only hooks on the five learned linear outputs before spatial averaging.',
            'Groups are equally weighted over observations unless marked actors_equal. left_only is the 75 left views with measured speed >=4 m/s and same-time front support below 128 pixels. This condition is not proof that all front observations are absent.',
            'Layers are ordered AlexNet relu1 to relu5. area_response and layer_area use crop-normalized feature-cell overlap with [core, body minus core, outside]. The original core is a 5x5 erosion on the 480 grid, minimum eight pixels. Missing cores contribute no core area. center_response is a sensitivity check using each feature receptive-field centre.',
            'Outside responses arise despite identical neutral RGB values outside the mask because filters see across the boundary. Area and centre assignments are map locations, not causal estimates of background error.',
            'input_shapley and input_layer use [core, edge] as input-error regions. gt_exchange_only contains scores when only one region is predicted, the other restored to the photograph. Each region receives half the interaction, equivalent to averaging both restoration orders. Nonlinear contributions and differences can be signed.',
            'The signed gap is G10 minus Omni40. Its five terms, three response regions and two input regions are separate additive decompositions of the same number. Do not add them across decompositions.',
            'Transition windows contain n before and n after loss of front score eligibility, for each of four cars. Speed, projected area and appearance can change simultaneously.'])
    print('SAVED',save(OUT/'summary.json',data,a.verify),check,resources(),flush=True)
    for name,d in summary.items():
        z=d['G10_minus_Omni'];print(name,d['n'],z['lpips'],z['input_shapley'],z['area_response'],flush=True)
if __name__=='__main__':main()
