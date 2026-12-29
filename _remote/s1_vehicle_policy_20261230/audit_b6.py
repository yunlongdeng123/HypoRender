"""Read-only B6 event diagnostics, independent of the training imports.
Run with the CPU environment and -IB. --write replaces only audit_b6.json.
--reference checks a B2 trajectory without writing a B6 receipt.
"""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import argparse, hashlib, io, json, zipfile, tempfile
from pathlib import Path
from collections import Counter
import numpy as np

HERE=Path(__file__).resolve().parent
W=Path('/root/autodl-tmp/_wsjob')
HEAD='s1_vehicle_b6_20261229'
EARLY=HERE.parent/'s1_vehicle_timing_20261229/early'
keys=('old','clone','split_children')
reasons=('split_parent','native_prune','capacity_prune')

def check(ok,label):
    if not ok:
        raise ValueError(label)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def stream(p,sources):
    """Freeze input length, ignore only an incomplete final line, never wait for a writer."""
    if not p.is_file():
        sources[p.name]=None
        return
    h=hashlib.sha256()
    with p.open('rb') as f:
        end=os.fstat(f.fileno()).st_size
        n=0
        while f.tell()<end:
            b=f.readline(min(end-f.tell(),2**20))
            check(b and (b.endswith(b'\n') or f.tell()==end),f'line length/truncation {p}')
            if not b.endswith(b'\n'):
                break
            h.update(b)
            n+=1
            yield json.loads(b)
        sources[p.name]=dict(rows=n,bytes=end,partial_tail=bool(end and not b.endswith(b'\n')),prefix_sha256=h.hexdigest())

def load_ledger(folder,z,step):
    path=f'lineage/B6_{step:06d}.npz'
    check(z['arm']=='B6' and z['step']==step and z['file']==path,'wrong event')
    check(z['source']==sha((EARLY/'lineage.py').read_bytes()),'lineage source differs')
    f=folder/path
    if not f.is_file():
        return None
    check(0<f.stat().st_size==z['bytes']<=192*2**20,'ledger length')
    b=f.read_bytes()
    check(sha(b)==z['sha256'],'ledger digest')
    with zipfile.ZipFile(io.BytesIO(b)) as archive:
        names=archive.namelist()
        check(len(names)==len(set(names))<=40 and all(v.compress_type==0 for v in archive.infolist()),'unexpected NPZ')
    with np.load(io.BytesIO(b),allow_pickle=False) as a:
        meta=json.loads(str(a['meta']))
        check(meta=={k:v for k,v in z.items() if k not in ('file','sha256','bytes')},'ledger metadata')
        return {k:a[k] for k in ('confidence_rejected','child_uid','parent_uid','actor_id','split','gained','outcome',
                                 'denominator','observed_hr','lost_actor_id','retired_uid','retired_actor_id','retired_reason')}

def family(a,z,names,partial):
    """Count parents once even if both split children survive."""
    ids=a['child_uid']
    parents=a['parent_uid']
    actor=a['actor_id']
    outcome=a['outcome']
    conf=a['confidence_rejected']
    split=a['split'].astype(bool)
    gain=a['gained']
    alive=outcome==0
    check(np.array_equal(ids,np.arange(z['next_before'],z['next_after'])) and len(ids)==z['children'],'uid sequence')
    check(np.all(parents<z['next_before']) and np.all(parents>=0),'invalid parent')
    check(np.isin(outcome,[0,2,3]).all() and np.isin(conf,[-1,0,1]).all(),'invalid child flags')
    check(np.isin(gain,[-1] if partial else [0,1]).all(),'invalid attribution')
    check(np.all(outcome[conf==1]==2),'rejected child survived')
    check((conf==1).sum()<=z['confidence_rejected']<=(conf!=0).sum(),'confidence bounds')
    check(np.all(a['denominator']>=a['observed_hr']),'bad exposure counts')
    check(np.isin(actor,[int(v[1:])+1 for v in names]).all(),'unknown actor')
    n=z['clones']
    m=z['split_parents']
    check(len(ids)==n+2*m and not split[:n].any() and split[n:].all(),'child order')
    check(np.array_equal(parents[n:n+m],parents[n+m:]) and np.array_equal(actor[n:n+m],actor[n+m:]),'split pairing')
    check(len(np.unique(parents[:n+m]))==n+m,'repeated parent')
    rid=a['retired_uid']
    rr=a['retired_reason']
    ta=a['retired_actor_id']
    check([(rr==i).sum() for i in (1,2,3)]==z['retired'],'retirement counts')
    recent=rid>=z['next_before']
    check(np.array_equal(rid[recent],ids[~alive]) and np.array_equal(rr[recent],outcome[~alive]),'retired new points')
    check(np.array_equal(ta[recent],actor[~alive]),'retired actor')
    if not partial:
        check(int(((gain==1)&alive).sum())==z['gained_kept'],'high-resolution survivors')
    result={}
    for name in names:
        k=int(name[1:])+1
        pick=actor==k
        pairs=pick[n:n+m]
        surv=alive[n:n+m].astype(int)+alive[n+m:]
        first=pick.copy()
        first[n+m:]=False
        high=a['observed_hr'][first]
        rejected=int((pick&(conf==1)).sum())
        ambiguous=int((pick&(conf==-1)).sum())
        result[name]=dict(
            confidence_rejected=rejected if not ambiguous else None,
            confidence_known=rejected,confidence_ambiguous=ambiguous,
            parents_with_survivor=int((pick[:n]&alive[:n]).sum()+(pairs&(surv>0)).sum()),
            split_parents_by_survivors=[int((pairs&(surv==j)).sum()) for j in range(3)],
            qualified_parent_observations=int(a['denominator'][first].sum()),
            qualified_parent_observed_hr=int(high.sum()),
            parents_without_observed_hr=int((high==0).sum()),
            gained_parents=None if partial else int((first&(gain==1)).sum()),
            lost_parents=None if partial else int((a['lost_actor_id']==k).sum()),
            gained_children_kept=None if partial else int((pick&(gain==1)&alive).sum()),
            gained_children=None if partial else int((pick&(gain==1)).sum()),
            kept=int((pick&alive).sum()),native_cut=int((pick&(outcome==2)).sum()),
            cap_cut=int((pick&(outcome==3)).sum()),
            old_cap_cut=int(((ta==k)&~recent&(rr==3)).sum()))
    return result

def describe(folder,row,c,t,window):
    step=row['step']
    stats=row.get('stats',{})
    g=stats.get('dynamic_grid_window')
    z=stats.get('vehicle_lineage')
    proxy=c.get('prune_proxy')
    names=t['actors']
    check(c['step']==step==t['step'] and c['actors']==names and t['qualified']==c['qualified'],'topology mismatch')
    check(sum(t['before'])==c['before'] and sum(t['after'])==row['dynamic_points']==c['after']<=c['cap'],'event totals')
    missing=[]
    partial=g.get('partial_after_restore') if g else None
    if g:
        check(g['actors']==names and g['qualified']==t['qualified'] and sum(g['denominator'])==c['denominator'],'grid mismatch')
    else:
        missing.append('dynamic_grid_window')
    details=None
    if z:
        for left,right in [('uid_before','uid_before'),('uid_after','uid_after'),('confidence_rejected','confidence_rejected'),
                           ('next_before','next_uid_before'),('next_after','next_uid_after'),('before','before'),('after','after')]:
            check(z[left]==c[right],left)
        check(not g or partial==z['partial_after_restore'],'partial window')
        partial=z['partial_after_restore']
        a=load_ledger(folder,z,step)
        if a is not None:
            details=family(a,z,names,partial)
        else:
            missing.append('lineage_npz')
    else:
        missing.append('vehicle_lineage')
    cut=sum(t['before_cap'])-c['after']
    if proxy:
        check(proxy['step']==step and proxy['cap']==c['cap'] and cut==proxy['old']['cut']+proxy['new']['cut'],'proxy mismatch')
    elif cut:
        missing.append('prune_proxy')
    actors={}
    for i,name in enumerate(names):
        def counts(obj):
            return {k:obj[k][i] for k in keys}
        before=t['before'][i]
        after=t['after'][i]
        clone=t['clone'][i]
        split=t['split'][i]
        q=t['qualified'][i]
        pr={k:counts(c['pruned'][k]) for k in reasons}
        kept=counts(c['retained'])
        proposed=counts(c['proposed'])
        check(q==clone+split and proposed==dict(old=0,clone=clone,split_children=2*split),'parents to children')
        check(pr['split_parent']==dict(old=split,clone=0,split_children=0),'split count')
        for k in keys:
            check(kept[k]+sum(v[k] for v in pr.values())==proposed[k]+(before if k=='old' else 0),'conservation')
        check(sum(kept.values())==after and after+sum(pr['capacity_prune'].values())==t['before_cap'][i],'cap balance')
        f=details[name] if details else None
        obs=None
        if g:
            total=g['denominator'][i]
            hi=g['observed_hr_denominator'][i]
            check(0<=hi<=total,'observed HR')
            obs=dict(point_observations=total,observed_hr=hi,low_only=None if partial else total-hi,
                     gained_parents=None if partial else g['gained'][i],lost_parents=None if partial else g['lost'][i],
                     **{k:g[k][i] for k in ('lo_norm','hi_norm','sum_norm','opposed')})
        if f:
            check(f['kept']==kept['clone']+kept['split_children'],'child survivors')
            for key,reason in [('native_cut','native_prune'),('cap_cut','capacity_prune')]:
                check(f[key]==pr[reason]['clone']+pr[reason]['split_children'],'child outcome')
            check(f['old_cap_cut']==pr['capacity_prune']['old'],'old cap loss')
            if g and not partial:
                check(all(obs[k]==f[k] for k in ('gained_parents','lost_parents')),'threshold attribution')
        x=proxy['by_actor'][name] if proxy else None
        if x:
            check(x['before']==t['before_cap'][i] and x['cut']==x['before']-after and x['old_cut']==pr['capacity_prune']['old'],'actor cap audit')
            check(x['reserve_after']==after+x['reserve_add']-x['reserve_pay'],'actor reserve balance')
        actors[name]=dict(before=before,after=after,change=after-before,observations=obs,
                          qualified=q,clone_parents=clone,split_parents=split,children=clone+2*split,
                          pruned=pr,retained=kept,old_removed_excluding_split=pr['native_prune']['old']+pr['capacity_prune']['old'],
                          lineage=f,proxy=x)
    old=sum(v['pruned']['capacity_prune']['old'] for v in actors.values())
    if proxy:
        check(old==proxy['old']['cut'],'old cut total')
        check(sum(v['proxy']['reserve_add'] for v in actors.values())==proxy['reserve_swaps']==sum(v['proxy']['reserve_pay'] for v in actors.values()),'reserve budget')
    return dict(step=step,window=window,cap=c['cap'],before=c['before'],after=c['after'],
                qualified=sum(t['qualified']),children=sum(t['clone'])+2*sum(t['split']),
                surviving_new=c['surviving_new'],confidence_rejected=c['confidence_rejected'],
                capacity_cut=cut,old_capacity_cut=old,point_observations=c['denominator'],
                observed_hr=sum(g['observed_hr_denominator']) if g else None,
                hr_observed_from=g['hr_observed_from'] if g else None,partial_after_restore=partial,
                lineage_sha256=z['sha256'] if details else None,
                reserve8={k:v for k,v in proxy.items() if k!='by_actor'} if proxy else None,
                missing=missing,actors=actors)


OBS_PIN='fd1159e54af3f1bc2942627fc1aa1cc51b931d549c5b3a594723ff9dcacbe5ec'

def opportunities():
    """Join only real draws to the fixed training-label manifest. Never import a trainer."""
    f=HERE/'observations.json'
    if not f.exists():
        return None
    b=f.read_bytes()
    check(sha(b)==OBS_PIN,'observation source differs')
    d=json.loads(b)
    return {(raw,cam):{actor:values for actor,*values in rows} for raw,cam,rows in d['views']}

def visibility_proxy(table,draws,names):
    if not table:
        return None
    out={}
    for name in names:
        counts=Counter()
        raws=set()
        cams=set()
        high_raw=set()
        for raw,cam,hi in draws:
            _,core,body,depth=table[raw,cam].get(name,(0,0,0,0))
            if core>=8:
                counts['core']+=1
                counts['pixels']+=core
                raws.add(raw)
                cams.add(cam)
                if hi:
                    high_raw.add(raw)
                    counts['core_hr']+=1
            counts['body']+=int(body>0)
            counts['depth']+=int(depth>0)
        out[name]=dict(core_views=counts['core'],core_pixels=counts['pixels'],
                       distinct_raw=len(raws),cameras=sorted(cams),
                       core_views_hr=counts['core_hr'],distinct_raw_hr=len(high_raw),
                       body_views=counts['body'],depth_views=counts['depth'])
    return out

def scan(p,base,mode,arm,table):
    src={}
    # Size cutoff first. Capacity and topology rows may appear before the final step record.
    caps={v['step']:v for v in stream(p/'capacity.jsonl',src)}
    topo={v['step']:v for v in stream(p/'topology.jsonl',src)}
    events=[]
    pending=[]
    win=Counter()
    draws=[]
    first=last=None
    first_open=None
    count=None
    low=high=0
    for r in stream(p/'steps.jsonl',src):
        i=r['step']
        if first is None:
            first=i
        check(last is None or last+1==i,'noncontiguous steps in '+str(p))
        last=i
        s=r.get('stats',{})
        check(s.get('grid_arm',arm)==arm,'unexpected arm')
        is_hr=s.get('rgb_width',480)==960
        high+=int(is_hr)
        low+=int(not is_hr)
        c=caps.get(i)
        if c:
            count=c['before']
        if count is None:
            count=r['dynamic_points']
        limit=835015 if i<5001 else 916483 if i<10001 else 957217 if i<12501 else 997952
        active=i<15000 and count<limit
        if active:
            if first_open is None:
                first_open=i
            win['high_steps' if is_hr else 'low_steps']+=1
            draws.append((r['raw'],r['camera_name'],is_hr))
        due=active and i>500 and i%100==0
        if c:
            check(c['cap']==limit and c['event']==due and c['collecting']==active,'capacity calendar')
        if due or i in topo or 'vehicle_lineage' in s:
            if c is None or i not in topo:
                pending.append(i)
            else:
                window=dict(first_logged=first_open,last=i,low_steps=win['low_steps'],high_steps=win['high_steps'])
                event=describe(p,r,c,topo[i],window)
                proxy=visibility_proxy(table,draws,topo[i]['actors'])
                if proxy is None:
                    event['missing'].append('observations.json')
                for name,v in event['actors'].items():
                    v['label_opportunities']=proxy[name] if proxy else None
                events.append(event)
            draws.clear()
            win.clear()
            first_open=None
        count=r['dynamic_points']
    pending.extend(sorted((set(topo)|{i for i,v in caps.items() if v['event']})-{e['step'] for e in events}-set(pending)))
    finish=p/'finished.json'
    closed=bool(finish.is_file() and first is not None and json.loads(finish.read_bytes())['step']==last)
    partial=bool(pending or any(s and s['partial_tail'] for s in src.values()) or not closed)
    return dict(mode=mode,path=str(p.relative_to(base)),first=first,last=last,low_steps=low,high_steps=high,
                partial_log=partial,pending_event_steps=pending,sources=src,events=events)

def report(ref):
    arm='B2' if ref else 'B6'
    base=W/('s1_vehicle_staged_20261229' if ref else HEAD)
    prefix='P05' if ref else 'U05'
    paths=[(base/prefix/'job'/name,'formal') for name in ('formal_R','formal_SH')]
    paths.extend((p,'formal') for p in sorted((base/'scale_z').glob('[0-9]*/run')))
    if not ref:
        paths.extend((base/'test/job'/k,'replay' if k=='replay' else 'engineering') for k in ('test_R','replay','test_SH'))
        paths.extend((p,'replay' if 'replay' in p.parent.name else 'engineering') for p in sorted((base/'scale_z/engineering').glob('*/*/run')))
    table=opportunities()
    legs=[scan(p,base,mode,arm,table) for p,mode in paths if (p/'steps.jsonl').is_file()]
    steps={k:sum(v['low_steps']+v['high_steps'] for v in legs if v['mode']==k) for k in ('formal','engineering','replay')}
    formal=sorted(e['step'] for v in legs if v['mode']=='formal' for e in v['events'])
    check(len(formal)==len(set(formal)),'duplicate formal events')
    status='waiting_for_steps' if not legs else 'waiting_for_formal_events' if not formal else 'formal_events_available'
    return dict(schema=1,arm=arm,base=str(base),script_sha256=sha(Path(__file__).read_bytes()),
        status=status,steps=steps,formal_event_steps=formal,
        opportunities_sha256=OBS_PIN if table else None,
        formal_10k_observed=steps['formal']>=10000 and any(v['mode']=='formal' and (v['last'] or 0)>=10000 for v in legs),
        definitions=dict(
            label_opportunities='Actual open-window draws with at least 8 eroded vehicle core pixels on the fixed 480 grid. Body and depth counts are separate proxies. None guarantee training signal.',
            observations='Point-step counts after visibility and confidence masking. Not distinct raw frames or views.',
            window='Only open steps logged in this leg. lo_norm, hi_norm, sum_norm and opposed cover the observed high-resolution segment.',
            partial_after_restore='A missing prefix can contain high-resolution evidence. Gained and lost attribution is withheld in that case.',
            confidence='Rejections are a subset of native child cuts. Ambiguous flags are separate and never allocated arbitrarily.',
            reserve8='Shadow protection of up to 8 old points per actor surviving native pruning. reserve_add and reserve_pay are swaps at fixed capacity. No training changes.',
            proxy='Null when the cap did not bind, or when listed in missing. No extrapolation to later steps.',
            status='Observational only. Smoke/replay are not formal. Missing and incomplete events are not zero. No checkpoint or metric acceptance implied.'),
        legs=legs)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--write',action='store_true')
    group.add_argument('--reference',action='store_true')
    a=parser.parse_args()
    r=report(a.reference)
    data=json.dumps(r,separators=(',',':'),allow_nan=False)+'\n'
    if a.write:
        dest=HERE/'audit_b6.json'
        with tempfile.NamedTemporaryFile('w',dir=HERE,prefix='.audit-',delete=False) as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(f.name,dest)
    print(json.dumps({k:v for k,v in r.items() if k not in ('legs','definitions')}))
    for leg in r['legs']:
        for e in leg['events']:
            print(leg['mode'],leg['path'],e['step'],e['before'],e['after'],e['old_capacity_cut'],
                  'a18',e['actors'].get('a18',{}).get('after'),'missing',e['missing'])

if __name__=='__main__':
    main()

