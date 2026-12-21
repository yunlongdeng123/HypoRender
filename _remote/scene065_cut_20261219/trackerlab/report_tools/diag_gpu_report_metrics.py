"""Compact paired diagnostic export. Usage: python -B diag_gpu_report_metrics.py DIAG/gpu/RUN OUT.json [--partial]."""
import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

NAMES = ('uniad', 'vad', 'sd')
STAGES = ('pilot', 'image', 'prefix', 'range', 'log')
SWAP = (40,45,50,55,60,65,75,85,95,115,130)
WINDOWS = dict(a17=(40,65), a3=(75,115), a9=(95,130))
EDGES = (0,7,10,14,20,30)
CAMERAS = ('front_left','front','front_right')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def compact(box):
    if box is None:
        return None
    fields = ('hit','within','score','error_m','id','candidate_id','local')
    out = {k:box[k] for k in fields if k in box}
    if box.get('query') is not None:
        out['query'] = compact(box['query'])
    if box.get('within'):
        require(box['error_m'] is not None and box['error_m'] <= 2.50001 and box['score'] is not None, 'box location')
    if box['hit']:
        require(box['within'] and box['score']>=.299999,'hit')
    if 'local' in box:
        q = box.get('query',box)
        require(box['local']==(q['score'] if q['within'] else 0.),'local confidence')
    return out


def intervention(r):
    out = {k:r[k] for k in ('raw','mode','name','gap_m','prefix_steps','prev_bev') if k in r}
    out['a17'] = compact(r['a17'])
    if 'xy_m' in r['a17']:
        out['a17']['xy_m'] = r['a17']['xy_m']
    if 'plan' in r:
        out['forward_m'] = [round(float(p[1]),5) for p in r['plan']]
    e = r.get('encoder')
    out['encoder'] = None
    out['temporal'] = None
    if e:
        require(len(e['layers'])==6 and e['raw']==r['raw'],'BEV layers')
        out['encoder'] = {'cells':e['cells']}
        for k in ('valid_mass','front_mass','roi_mass'):
            vals = [q[k] for q in e['layers']]
            if None in vals:
                require(k=='roi_mass' and all(v is None for v in vals),'partial projection stats')
                val = None
            else:
                val = round(statistics.mean(vals),7)
            out['encoder'][k] = val
    if r.get('temporal'):
        out['temporal'] = {k:r['temporal'][k] for k in ('history','split','shift_m_xy') if k in r['temporal']}
    return out


def camera_coverage(row, target):
    q = row[target]
    return [k for k in CAMERAS if q['box_rays'][k]>0 and q['mask'][k]['px']>=100]


def observations(rows, ref):
    """Check the complete, unmodified sweep.logged inventory and all common inputs."""
    idx = {(x['raw'],x['mode']):x for x in rows}
    expected = {(i+p,m) for p in (0,4) for m in ('real','switch','native')
                for i in (SWAP if m=='switch' else range(0,131,5))}
    require(set(idx)==expected and len(rows)==len(expected)==130,'log inventory')
    for (i,mode),r in idx.items():
        require(i%5==r['phase'],'log phase')
        if mode=='switch':
            require(r['bgr']==idx[i,'native']['bgr'],'different current images in switch and native')
        if mode=='real':
            require(r['bgr']!=idx[i,'native']['bgr'],'identical real and native')
        for a in WINDOWS:
            value = r[a]
            q = ref[i][a]
            require(value['visible']==bool(camera_coverage(ref[i],a))==(value['match'] is not None),'visibility')
            require(value['px']=={k:v['px'] for k,v in q['mask'].items()},'camera support')
            if value['visible']:
                require(math.dist(value['match']['xy_m'],q['xy_m'])<.00012,'different world point')
    return idx


def groups(rows, name, modes):
    """Disjoint miss reasons use emitted outputs. UniAD pre-gate values are kept separately."""
    block = [r for r in rows if r['visible']]
    out = dict(total=len(rows),n=len(block),excluded=len(rows)-len(block),raw=[r['raw'] for r in block])
    for arm in modes:
        boxes = [r['model'][name][arm] for r in block]
        require(all(b is not None for b in boxes),'absent comparison arm')
        hits = sum(int(b['hit']) for b in boxes)
        absent = sum(b['score'] is None for b in boxes)
        far = sum(not b['within'] and b['score'] is not None for b in boxes)
        low = sum(b['within'] and not b['hit'] for b in boxes)
        require(hits+absent+far+low==len(boxes),'miss categories')
        out[arm] = hits
        out['missing_'+arm] = absent
        out['far_'+arm] = far
        out['low_'+arm] = low
        out['within_'+arm] = hits+low
        out['mean_local_'+arm] = round(statistics.mean(b['local'] for b in boxes),6) if boxes else None
        if name=='uniad':
            out['query_within_'+arm] = sum(int(b['query']['within']) for b in boxes)
            out['query_hit_'+arm] = sum(int(b['query']['hit']) for b in boxes)
        if arm!='real':
            base=[r['model'][name]['real'] for r in block]
            out['lost_'+arm]=sum(a['hit'] and not b['hit'] for a,b in zip(base,boxes))
            out['recovered_'+arm]=sum(not a['hit'] and b['hit'] for a,b in zip(base,boxes))
    if 'native' in modes:
        out.update(lost=out['lost_native'],recovered=out['recovered_native'])
    return out


def domain(records,ref,summary=None):
    lookups={name:observations(rows,ref) for name,rows in records.items()}
    signature=None
    for rows in lookups.values():
        current={key:r['bgr'] for key,r in rows.items()}
        if signature is None:
            signature=current
        require(signature==current,'unpaired policy inputs')
    samples=[]
    for i,row in sorted(ref.items()):
        p=i%5
        for actor,(lo,hi) in WINDOWS.items():
            cams=camera_coverage(row,actor)
            entry=dict(raw=i,phase=p,target=actor,xy_m=row[actor]['xy_m'],cameras=cams,visible=bool(cams),
                       window=lo<=i-p<=hi,swapped=i-p in SWAP,model={})
            for name,index in lookups.items():
                entry['model'][name]={m:compact(index[i,m][actor]['match']) if (i,m) in index else None
                                      for m in ('real','native','switch')}
            samples.append(entry)
    require(len(samples)==162,'log samples')
    cohorts=[]
    for p in (0,4):
        for actor,(lo,hi) in WINDOWS.items():
            rows=[r for r in samples if r['phase']==p and r['target']==actor and r['window']]
            swaps=[r for r in rows if r['swapped']]
            native_n=sum(r['visible'] for r in rows)
            switch_n=sum(r['visible'] for r in swaps)
            cohorts.append(dict(phase=p,target=actor,begin=p+lo,end=p+hi,window_n=len(rows),
                                switch_n=switch_n,native_n=native_n,paired_n=switch_n,
                                omitted=[r['raw'] for r in rows if not r['swapped']],
                                excluded=[r['raw'] for r in rows if not r['visible']]))
            if summary is not None:
                for name in lookups:
                    for mode,selected in (('switch',swaps),('native',rows)):
                        a=groups(selected,name,('real',mode))
                        b=summary['models'][name]['log'][f'phase{p}_{actor}_{mode}']
                        require([a['real'],a[mode]]==b['hits'] and a['n']==b['n'] and
                                a['lost_'+mode]==b['lost'] and a['recovered_'+mode]==b['recovered'],'summary changed')
    require(sum(r['native_n'] for r in cohorts)==45 and sum(r['paired_n'] for r in cohorts)==25,'coverage')
    models={}
    for name in lookups:
        m=models[name]=dict(matched={},bins=[],window={},center_control={})
        for target in WINDOWS:
            rows=[r for r in samples if r['target']==target]
            matched=[r for r in rows if r['window'] and r['swapped']]
            m['matched'][target]=groups(matched,name,('real','switch','native'))
            m['window'][target]=groups([r for r in rows if r['window']],name,('real','native'))
            # Positive forward coordinate is referenced to the rear axle, not a bumper gap.
            for lo,hi in zip(EDGES,(*EDGES[1:],None)):
                chosen=[r for r in rows if r['xy_m'][1]>=lo and (hi is None or r['xy_m'][1]<hi)]
                m['bins'].append(dict(target=target,bin=f"[{lo},{hi if hi is not None else '+'})",
                                      **groups(chosen,name,('real','native'))))
        # Descriptive control: center within 1 m of the edited world center, in front camera only.
        primary=[r for r in samples if r['target']=='a9' and math.dist(r['xy_m'],[.22842,12.11902])<=1
                 and r['cameras']==['front']]
        m['center_control']=groups(primary,name,('real','native'))
    return dict(cohorts=cohorts,models=models,samples=samples)


def export(root,partial):
    d=root.parent.parent
    seal=read(d/'precheck.json')
    require(sha(d/'real.json')==seal['receipts']['real.json'],'real references')
    ref={r['raw']:r for r in read(d/'real.json')['steps']}
    path=root/'summary.json'
    summary=read(path) if path.exists() else None
    if summary is not None:
        require(summary['source']==sha(d/'precheck.json') and summary['actions_applied']==0,'summary source')
    elif not partial:
        raise ValueError('expected completed score_study.py summary')
    payload=dict(schema='scene065-diag-report-v1',run=root.name,complete=False,summary=summary,
                 summary_sha256=sha(path) if summary else None,files={},forwards=0,exporter_sha256=sha(Path(__file__)))
    records={}
    for stage in STAGES:
        payload['files'][stage]={}
        if stage!='log':
            payload[stage]={}
        for name in NAMES:
            p=root/stage/name/'complete.json'
            if not p.exists() and partial and summary is None:
                continue
            sig=sha(p)
            if summary is not None:
                require(sig==summary['results'][stage][name],'score binding')
            data=read(p)
            require(data['policy']==name and data['phase']==stage and not data['closed_loop'],'job metadata')
            require(data['weight']==seal['weights'][name]['sha256'] and data['code']==seal['code'],'run source')
            require(data['forwards']==seal['counts'][name][stage],'incomplete run')
            payload['files'][stage][name]=dict(sha256=sig,forwards=data['forwards'],seconds=round(data['seconds'],3),
                                              peak_mib=round(data['peak_mib'],2))
            payload['forwards']+=data['forwards']
            if stage=='log':
                records[name]=data['observations']
            else:
                payload[stage][name]=[intervention(r) for r in data['observations']]
    payload['real']=domain(records,ref,summary)
    payload['complete']=summary is not None and payload['forwards']==seal['synthetic_routes']
    if not partial:
        require(payload['complete'],'completion')
    return payload


def self_test(d):
    """Only construct synthetic assignments in memory, never save them as scores."""
    ref={r['raw']:r for r in read(d/'real.json')['steps']}
    def fake(name,raw,mode):
        k=(raw//5+('real','switch','native').index(mode))%4
        r=dict(raw=raw,phase=raw%5,mode=mode,bgr='r' if mode=='real' else 'n')
        for alias in WINDOWS:
            q=ref[raw][alias]
            visible=bool(camera_coverage(ref[raw],alias))
            b=dict(hit=k==0,within=k<2,score=[.65,.25,.43,None][k],error_m=[1.,.5,5.,None][k],
                   xy_m=q['xy_m'],local=[.65,.25,0.,0.][k],id=None)
            if name=='uniad':
                b['query']=dict(b)
            r[alias]=dict(match=b if visible else None,visible=visible,px={n:v['px'] for n,v in q['mask'].items()})
        return r
    rec={n:[fake(n,i,m) for i in ref for m in ('real','native','switch') if m!='switch' or i-i%5 in SWAP]
         for n in NAMES}
    obj=domain(rec,ref)
    for n,stats in obj['models'].items():
        require([stats['matched'][a]['n'] for a in WINDOWS]==[11,8,6],'paired')
        require([stats['window'][a]['n'] for a in WINDOWS]==[11,18,16],'native')
        require(stats['center_control']['raw']==[89,90,94,95,99],'center control')
    for name in ('vad','sd'):
        hist=read(d/f'history_{name}.json')
        for r in hist['trace']:
            intervention(dict(r,mode='history'))
    r=dict(raw=75,mode='warm',name='actual',a17=rec['uniad'][0]['a17']['match'],
           encoder=dict(raw=75,cells=41,layers=[dict(valid_mass=.8,front_mass=.75,roi_mass=None)]*6),
           temporal=dict(history=True,split=False))
    require(intervention(r)['encoder']['front_mass']==.75,'encoder')
    try:
        domain({'sd':rec['sd'][:-1]},ref)
    except ValueError:
        pass
    else:
        raise ValueError('missing record test')
    print('Synthetic coverage and archived CPU tests passed. No scores exported.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('output',type=Path,nargs='?')
    parser.add_argument('--partial',action='store_true')
    parser.add_argument('--selftest',action='store_true',help='Pass the diagnostic source folder instead of a run')
    args=parser.parse_args()
    if args.selftest:
        self_test(args.root)
        return
    require(args.output is not None,'output path required')
    result=export(args.root.resolve(),args.partial)
    data=(json.dumps(result,allow_nan=False,separators=(',',':'))+'\n').encode()
    if args.output.exists():
        require(args.output.read_bytes()==data,'use a new output path')
    else:
        with args.output.open('xb') as f:
            f.write(data)
    print(json.dumps(dict(complete=result['complete'],forwards=result['forwards'],bytes=len(data),sha256=sha(args.output))))


if __name__=='__main__':
    main()
