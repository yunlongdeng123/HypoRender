"""Read staged.py capacity counters and position_lr.py per-actor topology, without model tensors."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLAN = HERE.parent / 'design.json'
TYPES = ('old', 'clone', 'split_children')
REASONS = ('split_parent', 'native_prune', 'capacity_prune')


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def lines(data):
    return [json.loads(x) for x in data.splitlines() if x.strip()]


def counts(vec, labels):
    check(len(vec) == len(labels) and all(type(x) is int and x >= 0 for x in vec), 'bad actor counts')
    return dict(zip(labels, vec))


def reference(arm):
    raw = PLAN.read_bytes()
    design = json.loads(raw)
    pred = design['projected_first_overflow_only'][arm]
    # Resolve the reference label through the design rather than the current run directory.
    key, = [name for name in design['sources_sha256'] if name.endswith('/records/'+pred['parent']+'.json')]
    receipt = (PLAN.parent.parent/key).read_bytes()
    check(digest(receipt) == design['sources_sha256'][key], 'reference receipt digest mismatch')
    series = {x['step']:x for x in json.loads(receipt)['timeline'] if x['step'] <= pred['step']}
    pre = sum(series[pred['step']]['before_cap'])
    check(pre == pred['pre_cap'] == pred['excess']+pred['cap'], 'mismatched forecast')
    return dict(design_sha256=digest(raw), receipt_sha256=digest(receipt),
                historical_projection=pred, reference=series, fixed=design['fixed'])


def load_stage(path):
    path = path.resolve()
    sources = {}
    def read(name, optional=False):
        p = path/name
        if optional and not p.exists():
            return b''
        raw = p.read_bytes()
        sources[name] = digest(raw)
        return raw

    cfg = json.loads(read('effective_protocol.json',True) or b'{}')
    req = json.loads(read('request_z.json',True) or b'{}')
    done = json.loads(read('finished.json',True) or b'{}')
    # Extension smoke/replay also uses phase=formal. request_z.kind takes precedence.
    phase = cfg.get('phase')
    kind = req.get('kind', phase)
    smoke = done.get('counters',{}).get('smoke', False)
    if kind in ('smoke','replay') or phase in ('smoke','replay') or smoke:
        origin = 'engineering'
    elif phase in ('formal','warmup') and kind in ('formal','warmup'):
        origin = 'formal'
    else:
        origin = 'unverified'
    rows = lines(read('capacity.jsonl'))
    check(rows, 'empty capacity log at '+str(path))
    start = cfg.get('start_step',rows[0]['step']-1)
    end = done.get('step',rows[-1]['step'])
    check(start >= 0 and end > start and rows[0]['step']==start+1, 'wrong stage origin at '+str(path))
    required = {start+1}
    required.update(range((start//100+1)*100, min(15000,end)+1, 100))
    required.update(s for s in (5001,10001,12501) if start < s <= end)
    check([r['step'] for r in rows] == sorted(required), 'incomplete capacity sequence at '+str(path))
    raw = read('topology.jsonl',True)
    top = lines(raw)
    steps = [r['step'] for r in rows if r['event']]
    check([r['step'] for r in top] == steps, 'capacity/topology steps disagree at '+str(path))
    meta = dict(directory=str(path), origin=origin, phase=phase, kind=kind, start_after=start,
                through=end, complete=done.get('status')=='TRAIN_CHECKPOINT_COMPLETE',
                method=cfg.get('method'), actor_scale=(path/'actor_scale.json').exists(), sha256=sources)
    return meta, rows, {r['step']:r for r in top}


def by_actor(row, topo):
    labels = row['actors']
    step = row['step']
    check(len(labels) == len(set(labels)) > 0 and set(labels) == set(topo['actors'])
          and len(topo['actors'])==len(labels), (step,'duplicate or changed actor labels'))
    def unpack(d):
        return {k:counts(d[k],labels) for k in TYPES}
    proposal, keep = unpack(row['proposed']), unpack(row['retained'])
    pr = {key:unpack(row['pruned'][key]) for key in REASONS}
    native = {k:counts(topo[k],topo['actors']) for k in
              ('before','qualified','clone','split','before_cap','after')}
    check(counts(row['qualified'],labels) == native['qualified'], (step,'qualified'))
    check(row['before']==sum(native['before'].values()) and row['after']==sum(native['after'].values()),
          (step,'actor totals'))
    actors = {}
    for a in labels:
        start = native['before'][a]
        clone, split = native['clone'][a], native['split'][a]
        issued = [start,clone,2*split]
        check(clone+split == native['qualified'][a] <= start, (step,a,'candidate partition'))
        check([proposal[k][a] for k in TYPES] == [0,clone,2*split], (step,a,'proposed'))
        check([pr['split_parent'][k][a] for k in TYPES] == [split,0,0], (step,a,'split'))
        check([keep[k][a]+sum(pr[q][k][a] for q in REASONS) for k in TYPES] == issued,
              (step,a,'row conservation'))
        left = sum(keep[k][a] for k in TYPES)
        def pair(reason):
            return (pr[reason]['old'][a], pr[reason]['clone'][a]+pr[reason]['split_children'][a])
        no, nn = pair('native_prune')
        co, cn = pair('capacity_prune')
        check(left==native['after'][a] and left+co+cn==native['before_cap'][a], (step,a,'cap'))
        actors[a] = dict(before=start,qualified=clone+split,split_parents=split,
            clones=clone,split_children=2*split,native_old=no,native_new=nn,
            before_cap=left+co+cn,cap_old=co,cap_new=cn,old_kept=keep['old'][a],
            new_kept=keep['clone'][a]+keep['split_children'][a],after=left)
    total = {k:sum(x[k] for x in actors.values()) for k in next(iter(actors.values()))}
    check(total['cap_old']+total['cap_new'] == max(0,total['before_cap']-row['cap']), (step,'global excess'))
    check(total['clones'] == row['first_split_uid']-row['next_uid_before'] and
          total['split_children']==row['next_uid_after']-row['first_split_uid'] and
          row['next_uid_after']==row['next_uid'], (step,'UID ranges'))
    check(row['surviving_new']==total['new_kept'] and row['denom_after']==0, (step,'retention'))
    return actors,total


def update_bounds(step, actors, bounds, seeds):
    # Per-car membership in the seed cohort is not logged. Derive conservative intervals,
    # then tighten them with the exact global birth-zero count for this event.
    lower, upper = {}, {}
    for a,r in actors.items():
        lo,hi = bounds.get(a,(0,r['before']))
        lower[a] = max(0, lo-(r['before']-r['old_kept']))
        upper[a] = min(hi,r['old_kept'])
    low, high = sum(lower.values()),sum(upper.values())
    check(low<=seeds<=high,(step,'impossible seed cohort'))
    return {a:[max(lower[a],seeds-high+upper[a]), min(upper[a],seeds-low+lower[a])] for a in actors}


def compare(step, actors, total, history):
    expected = history['reference'].get(step)
    if not expected:
        return None
    check(set(expected['actors'])==set(actors), (step,'reference labels'))
    delta = {}
    for k,field in [('before','before'),('qualified','qualified'),('clones','clone'),
                    ('split_parents','split'),('before_cap','before_cap')]:
        d = {a:actors[a][k]-v for a,v in zip(expected['actors'], expected[field]) if actors[a][k]!=v}
        if d:
            delta[k]=d
    return dict(step=step, pre_cap_difference=total['before_cap']-sum(expected['before_cap']),
                per_actor_nonzero_differences=delta, matched_counts=not delta)


def evaluate(arm, stages, history):
    origins = {m['origin'] for m,_,_ in stages}
    check(len(origins)==1,'engineering, formal and unverified phases cannot be mixed')
    origin, = origins
    first = stages[0][0]['start_after']
    if origin=='formal' and first==0:
        check(stages[0][0]['actor_scale']==(arm=='B1+B2'), 'wrong actor initialization for requested arm')
    expected = history['historical_projection']
    limits = sorted((int(k),v) for k,v in history['fixed']['cap'].items())
    events, comparisons, erased = [], [], []
    counts_prev = births_prev = uid = before = next_uid = None
    end, bounds, cumulative = first, {}, {}
    prefix = first<600
    crossing = None
    last_status = None
    for meta,rows,top in stages:
        check(meta['start_after']==end, 'non-contiguous or overlapping phases')
        end = meta['through']
        for r in rows:
            step, n = r['step'],r['before']
            cap = max(v for s,v in limits if step>=s)
            collecting = n<cap and step<15000
            due = collecting and step>500 and step%100==0
            check((before is None or before==n) and n<=cap and r['cap']==cap,(step,'capacity'))
            check(r['collecting']==collecting and r['event']==due,(step,'event clock'))
            before = r['after']
            last_status = dict(step=step,count=before,capacity=cap,next_uid=r['next_uid'])
            if not due:
                check(before==n and (next_uid is None or r['next_uid']==next_uid),(step,'unexpected change'))
                next_uid = r['next_uid']
                continue
            check((next_uid is None or r['next_uid_before']==next_uid) and
                  (uid is None or r['uid_before']==uid), (step,'UID continuity'))
            uid,next_uid=r['uid_after'],r['next_uid']
            actors,total = by_actor(r,top[step])
            if counts_prev is not None:
                check({a:t['before'] for a,t in actors.items()}==counts_prev,(step,'actor continuity'))
            counts_prev = {a:t['after'] for a,t in actors.items()}
            cohorts = {int(k):v for k,v in r['surviving_by_birth'].items()}
            check(sum(cohorts.values())==before and cohorts.get(step,0)==total['new_kept']
                  and all(0<=k<=step and v>=0 for k,v in cohorts.items()), (step,'cohorts'))
            if births_prev is not None:
                check(all(v<=births_prev.get(k,0) for k,v in cohorts.items() if k<step), (step,'cohort increase'))
            elif step==600:
                check(set(cohorts)<={0,600}, (step,'unexpected initial cohort'))
                bounds={a:(t['before'],t['before']) for a,t in actors.items()}
            births_prev = cohorts
            bounds=update_bounds(step,actors,bounds,cohorts.get(0,0))
            for a,t in actors.items():
                c=cumulative.setdefault(a,dict(start=t['before']))
                for k in ('native_old','native_new','cap_old','cap_new','split_parents',
                          'clones','split_children','new_kept'):
                    c[k]=c.get(k,0)+t[k]
                c.update(after=t['after'],seed_bounds=bounds[a])
                check(c['start']+c['new_kept']-c['native_old']-c['cap_old']-c['split_parents']==t['after'],
                      (step,a,'cumulative conservation'))
                if t['before'] and not t['after']:
                    erased.append(dict(step=step,actor=a,before=t['before'],before_cap=t['before_cap'],
                        last_removal='capacity_prune' if t['before_cap'] else 'pre_capacity'))
            if prefix:
                comparison=compare(step,actors,total,history)
                if comparison is not None:
                    comparisons.append(comparison)
                    if not comparison['matched_counts']:
                        prefix=False
            if total['cap_old']+total['cap_new'] and crossing is None:
                crossing=dict(step=step,pre_cap=total['before_cap'],excess=total['cap_old']+total['cap_new'])
                prefix=False
            events.append(dict(step=step,cap=cap,totals=total,actors=actors,
                         confidence_rejected=r['confidence_rejected'],contributing=r['contributing'],
                         denominator=r['denominator'],seeds=cohorts.get(0,0),uid_after=uid))
    diff=None
    if first < 600 and crossing:
        diff={k:crossing[k]-expected[k] for k in ('step','pre_cap','excess')}
    return dict(arm=arm,origin=origin,formal=origin=='formal',through=end,
        complete=all(m['complete'] for m,_,_ in stages), stages=[m for m,_,_ in stages],
        design_sha256=history['design_sha256'],reference_sha256=history['receipt_sha256'],
        historical_projection=expected,observed_first_overflow_in_input=crossing,
        observed_minus_projected=diff, prefix_counts=comparisons, last_log=last_status,
        erased=erased, actors=cumulative, surviving_by_birth=births_prev, events=events,
        notes=['Old denotes rows alive immediately before this event. New denotes current children only.',
               'Native pruning includes rejected births. Confidence rejection is a diagnostic, not a separate loss.',
               'Per-car initial seed membership is bounded. Birth totals are exact across all actors.',
               'Prefix deltas compare counts only through first mismatch or capacity cut. They do not prove equal parameters.'])


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--arm',choices=['B2','B1+B2'],required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('folders',nargs='+',type=Path)
    opt=ap.parse_args()
    data=evaluate(opt.arm,[load_stage(p) for p in opt.folders], reference(opt.arm))
    data['script_sha256']=digest(Path(__file__).read_bytes())
    check(opt.out.suffix=='.json','provide a JSON output')
    opt.out.parent.mkdir(parents=True,exist_ok=True)
    with opt.out.open('x',encoding='utf-8') as f:
        json.dump(data,f,ensure_ascii=False,allow_nan=False,separators=(',',':'))
        f.write('\n')
    print(json.dumps({k:data[k] for k in ['arm','origin','through','complete','observed_first_overflow_in_input',
                          'observed_minus_projected','erased','last_log']}))


if __name__=='__main__':
    main()
