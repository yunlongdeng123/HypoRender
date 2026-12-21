"""Pairwise summaries, 10-frame time blocks, and compact diagnostics."""
from pathlib import Path
import csv, json, sys
import numpy as np
from geometry import A,W,D,CAM,check,read,save,sha,require
from evaluate import BASE

def ratio(a,b):
    return float(100*(b-a)/a) if a else None

def interval(rows,values):
    # Nonoverlapping 10-raw blocks. All actors and cameras of a time stay together.
    # Descriptive resampling on this drive, not population uncertainty.
    k=np.array([x['raw']//10 for x in rows])
    n=np.bincount(k,minlength=20)
    if sum(n>0)<4:
        return None
    s=np.bincount(k,weights=values,minlength=20)
    choose=np.random.default_rng(65021).integers(20,size=(5000,20))
    a,b=s[choose].sum(1),n[choose].sum(1)
    return np.percentile(a[b>0]/b[b>0],[2.5,97.5]).tolist()

def color(rows):
    if not rows:
        return None
    q=np.array([i['mae'] for i in rows])
    n=np.array([i['n'] for i in rows])
    avg=q.mean(0)
    out=dict(units=len(q),frames=len(set(r['raw'] for r in rows)),points=int(n.sum()),mae=avg.tolist(),
             recam_vs_native_pct=ratio(avg[1],avg[2]),recam_lower=int((q[:,2]<q[:,1]).sum()),
             weighted_mae=np.average(q,0,n).tolist(),block_delta=interval(rows,q[:,2]-q[:,1]))
    for field in ('gradient','mae_uncompensated','real_delta_error','exact_mae'):
        out[field]=np.mean([x[field] for x in rows],0).tolist()
    core=[r['core_mae'] for r in rows if r['core_n']>=30]
    out['core_units']=len(core)
    out['core_mae']=np.mean(core,0).tolist() if core else None
    out['lk_pass_points']=np.sum([x['matches'] for x in rows],0).tolist()
    out['lk_common_points']=sum(x['common'] for x in rows)
    return out

def position(rows):
    pool=[x for x in rows if 'estimates' in x['shift']]
    if not pool:
        return None
    estimates=[x['shift']['estimates'] for x in pool]
    mask=np.array([[e['ok'] for e in m] for m in estimates])
    good=mask.all(1)
    common=[x for x,ok in zip(pool,good) if ok]
    out=dict(eligible=len(mask),matched=mask.sum(0).tolist(),common=len(common))
    if not common:
        return out
    q=np.array([[e['px'] for e in m] for m in estimates])[good]
    avg=q.mean(0)
    out.update(mean_px=avg.tolist(),median_px=np.median(q,axis=0).tolist(),
               recam_vs_native_pct=ratio(avg[1],avg[2]),recam_lower=int((q[:,2]<q[:,1]).sum()),
               block_delta=interval(common,q[:,2]-q[:,1]),frames=len(set(x['raw'] for x in common)))
    return out

def reduce_group(allrows,veh):
    eligible=[x for x in allrows if x['n']>=30]
    return dict(total=len(allrows),raws=len(set(x['raw'] for x in allrows)),
                all_points=sum(x['n'] for x in allrows),all_units=color(allrows),main=color(eligible),
                position=position(eligible) if veh else None)

def main(tag):
    base=D/tag
    full=read(base/'all/results.json')
    require(full['routes'][:3]==BASE,'base order')
    ctrl=read(base/'control.json')
    test=read(base/'tests.json')
    require(ctrl['result_sha']==test['results_sha256']==sha(check(base/'all/results.json')),'audit linkage')
    contract=W/'S1_front3_vehicle_box_only_20261210/checks/front3_contract.json'
    require(read(contract,'1fc45a3740df8af7f91ce537af4865ba6033dde231caf64533c32b2054d61ce6')['temporal_split']=='raw%5!=4 fit, raw%5==4 held out','split')
    allrows=[{**x,**y} for x,y in zip(full['rows'],ctrl['rows'],strict=True)]
    summary={}
    for v in (True,False):
        main='vehicle' if v else 'static'
        data=[x for x in allrows if (x['group']!='static')==v]
        for key in ('all','LF','FR','held','fit','before99','from99'):
            group=[x for x in data if {'all':True,'LF':x['pair']=='LF','FR':x['pair']=='FR',
                   'held':x['raw']%5==4,'fit':x['raw']%5!=4,'before99':x['raw']<99,'from99':x['raw']>=99}[key]]
            summary[main+'_'+key]=reduce_group(group,v)
        if v:
            for actor in sorted(set(x['group'] for x in data)):
                summary[actor]=reduce_group([x for x in data if x['group']==actor],True)
                summary['without_'+actor]=reduce_group([x for x in data if x['group']!=actor],True)
    geo=read(D/'motion/index.json')
    views=[r['stats'][cam] for r in geo['rows'] for cam in CAM.values()]
    cal={k:np.percentile([row[k] for row in views],[0,50,100]).tolist()
         for k in ['p50_px','p95_px','central_p50_px']}
    def flatten(x):
        if not isinstance(x,list):
            return x
        return [round(v,5) if v is not None else None for v in x]
    compact=[]
    for x in allrows:
        est=(x['shift'] or {}).get('estimates',[])
        compact.append(dict(raw=x['raw'],pair=x['pair'],group=x['group'],n=x['n'],
              mae=flatten(x['mae']),delta=flatten(x['real_delta_error']),
              gradient=flatten(x['gradient']),pos_samples=(x['shift'] or {}).get('samples'),
              px=flatten([s['px'] if s['ok'] else None for s in est])))
    root=base/'light'
    root.mkdir(exist_ok=True)
    fields=['raw','pair','group','n','pos_samples']+[name+'_'+m for name in ('mae','delta','gradient','px') for m in full['routes']]
    with (root/'observations.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(fields)
        for row in compact:
            writer.writerow([row[k] for k in fields[:5]]+sum([row[k] or [None]*len(full['routes']) for k in ('mae','delta','gradient','px')],[]))
    summary_doc=dict(routes=full['routes'],scene='waymo-val-065',raws=199,cameras=3,adjacent_pairs=len({(x['raw'],x['pair']) for x in allrows}),
        all_points=sum(x['n'] for x in allrows),candidate_units=len(allrows),
        image_checks=597*len(full['routes']),groups=summary,calibration=cal,
        contract_sha256=sha(check(contract)),registration_sha256=full['input_sha256'],geometry_sha256=full['geometry'],
        result_sha256=test['results_sha256'],source_sha256=geo['segment_sha256'],
        controls_sha256=sha(check(base/'control.json')),rows_sha256=sha(check(root/'observations.csv')),
        tests=test,work_dir=str(base),source_dir=str(A),geometry_dir=str(D/'motion'))
    save(root/'summary.json',summary_doc)
    save(root/'samples.json',compact)
    for name,g in summary.items():
        if not g['main']:
            continue
        c=g['main']; p=g['position']
        print(name,g['total'],c['units'],c['points'],np.round(c['mae'],3),np.round(c['real_delta_error'],2),
              p and (p['common'],np.round(p.get('mean_px',[]),2)))
    for key in ('vehicle_all','static_all'):
        print(key,summary[key]['main'],summary[key]['position'])
    print('all',summary_doc['all_points'],summary_doc['adjacent_pairs'],cal)

if __name__=='__main__':
    main(sys.argv[1] if len(sys.argv)>1 else 'paired')

