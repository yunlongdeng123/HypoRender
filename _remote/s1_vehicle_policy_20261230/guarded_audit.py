"""CPU-only audit of vehicle growth on U (B6) and V (guarded B6).
nice -n 19 python -IB guarded_audit.py [--json] [--require 10000|25000]
No checkpoint reads, writes or training imports. Missing evidence is not zero.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = ''
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
os.nice(19 - os.nice(0))
os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import audit_b6 as base
import numpy as np
import observations

JOBS = {'U':base.W/base.HEAD,'V':base.W/'s1_vehicle_guarded_20261230'}
CLOUD = Path('/cloud/cloud-s3fs')
VAULT = CLOUD/'HypoRender-065-20261219/_wsjob'
NAMES = observations.ACTORS
LIMITS = (2000,5000,10000,15000,20000,25000)
# Six-field reference prefixes from the completed Z baseline (close25.KEYS).
REFERENCE = {10000:'419fbd3215b7f6722d8be83b26fd8c3ac62c1e4d094456d45a1a776172dd3536',
             25000:'6a8d9916d68ac1858393dd5bb72850b98f8218c4ca65f3974845aaa23ecb85c3'}
DRAWS = ('step','camera_name','raw','observation_id','pose_timestamp','time_shift')
check, sha = base.check, base.sha
SOURCES = ('growth.py','observations.py','observations.json')
POLICY = {k:sha((HERE.parent/JOBS['V'].name/k).read_bytes()) for k in SOURCES}
check(POLICY == {k:sha((HERE/k).read_bytes()) for k in SOURCES},'policy copy drift')


def mounts():
    result = {}
    for p in [Path('/'), HERE, *JOBS.values(), CLOUD]:
        info = os.statvfs(p)
        result[str(p)] = dict(free=info.f_bavail*info.f_frsize,
            fs=subprocess.check_output(['findmnt','-n','-o','FSTYPE','-T',str(p)],text=True).strip())
    return result


class Evidence:
    """Prefer local metadata. An archive fallback must match its receipt."""
    def __init__(self, job, folder, archive, cloud_ok):
        self.job, self.folder = job, folder
        self.archive = archive
        self.cloud_ok = cloud_ok
        self.remote = []
        self.checked = set()
        self.files = json.loads(archive.read_bytes())['files'] if archive.is_file() else {}

    def __truediv__(self, name):
        check(name in ('finished.json','capacity.jsonl','steps.jsonl','topology.jsonl',
                       'growth_binding.json','effective_protocol.json','receipt.json','complete.json')
              or (name.startswith('lineage/B6_') and name.endswith('.npz')), 'unexpected evidence')
        return self.resolve(self.folder/name)

    def resolve(self, local):
        rel = str(local.relative_to(self.job))
        if local.is_file():
            return local
        ref = self.files.get(rel)
        if not ref or not self.cloud_ok:
            return local
        p = Path(ref['path'])
        check(p.is_relative_to(VAULT/self.job.name/'meta') and '..' not in p.parts,
              'unexpected archive path')
        if not p.is_file():
            return local
        check(0 < p.stat().st_size == ref['bytes'] <= 192*2**20, 'archive length')
        if rel not in self.checked:
            with p.open('rb') as f:
                h = hashlib.sha256()
                for block in iter(lambda:f.read(1<<20), b''):
                    h.update(block)
            check(h.hexdigest() == ref['sha256'], 'archive digest')
            self.checked.add(rel)
            self.remote.append(rel)
        return p

    def metadata(self, name):
        path = self/name
        return json.loads(path.read_bytes()) if path.is_file() else None


def capacity(step):
    return 835015 if step < 5001 else 916483 if step < 10001 else 957217 if step < 12501 else 997952


def gate_detail(growth, pre, i, n_raw, q, split, before, partial):
    stages = {k:growth[k][i] for k in ('raw_qualified','repeated','eligible','selected')}
    raw, repeated, ready, selected = stages.values()
    check(all(type(x) is int and x>=0 for x in stages.values()), 'invalid counts')
    check(growth['distinct_raw'][i] == n_raw and before >= raw >= repeated >= ready >= selected == q,
          'growth gates disagree')
    check(ready == (repeated if n_raw >= 2 else 0), 'identity eligibility')
    check(split == growth['split'][i] and split <= max(0,before-8), 'split core violated')
    rgb = None
    if partial:
        check(pre is None,'resumed window has unsupported attribution')
    else:
        rgb = {k:pre[k][i] for k in ('no_rgb','gained','lost')}
        gain, loss, low = rgb['gained'],rgb['lost'],rgb['no_rgb']
        check(raw == low + gain - loss and 0 <= gain <= raw and 0 <= loss <= low <= before,
              'pre-budget RGB mismatch')
    return dict(**stages,pre_budget_rgb=rgb)


def split_details(ledger, z, i):
    n, m = z['clones'],z['split_parents']
    mask = ledger['actor_id'][n:n+m] == i
    conf = ledger['confidence_rejected'][n:].reshape(2,m)
    outcome = ledger['outcome'][n:].reshape(2,m)
    both = (outcome == 2).all(axis=0)
    known = (conf == 1).all(axis=0)
    possible = (conf != 0).all(axis=0) & both
    return dict(both_native_cut=int((mask & both).sum()),
                both_confidence_rejected=int((mask & known).sum()),
                both_confidence_uncertain=int((mask & possible & ~known).sum()),
                no_child_survived=int((mask & (outcome != 0).all(axis=0)).sum()))


def event(arm, files, row, c, t, obs):
    v = arm == 'V'
    step, stats = row['step'],row['stats']
    start = 500 if step == 600 else step-99
    labels = obs.at(step,start=start)
    g, z = stats['dynamic_grid_window'],stats['vehicle_lineage']
    partial = g['partial_after_restore']
    check(g['actors'] == c['actors'] == t['actors'] == list(NAMES),'actor order')
    check(g['qualified'] == c['qualified'] == t['qualified'], 'qualified mismatch')
    check(sum(g['denominator']) == c['denominator'] and not c['denom_after'], 'denominator')
    check(g['hr_observed_from'] == z['hr_observed_from'] and partial == z['partial_after_restore'],
          'gradient prefix mismatch')
    check(start <= g['hr_observed_from'] <= step if partial else g['hr_observed_from'] == start,
          'window start mismatch')
    check(c['before'] == sum(t['before']) == z['before'] and
          c['after'] == sum(t['after']) == z['after'] == row['dynamic_points'], 'event totals')
    check(c['uid_before'] == z['uid_before'] and c['uid_after'] == z['uid_after'] and
          c['next_uid_before'] == z['next_before'] and c['next_uid_after'] == z['next_after']
          and c['confidence_rejected'] == z['confidence_rejected'], 'lineage header')
    room = c['cap']-c['before']
    growth, pre = stats.get('growth_policy'),stats.get('pre_budget_rgb')
    if v:
        check(growth and growth['method']=='B6-guarded' and growth['first']==start and
              growth['last']==step and growth['actors']==list(NAMES), 'missing or wrong V policy')
        deferred=growth['split_deferred']
        ready=sum(growth['eligible'])
        check(0<=deferred<=ready and sum(growth['selected'])==min(room,ready-deferred),
              'deferred or unused capacity')
        check(growth['room']==room and sum(growth['selected'])<=room and
              c['after']<=c['before']+sum(growth['selected']), 'over budget')
        check(partial or pre is not None,'missing pre-budget RGB')
    else:
        check(not growth and pre is None,'U mixed with V')
    a = base.load_ledger(files,z,step)
    families = None
    if a is not None:
        families = base.family(a,z,list(NAMES),partial)
        if v:
            parents = np.unique(a['parent_uid']).astype('<i8')
            check(sha(parents.tobytes())==growth['admitted_uid_sha256'], 'wrong admitted parent IDs')
            check((a['denominator']>=2).all() and (a['denominator']<=step-start+1).all(),
                  'insufficient point support')
            if not partial:
                check(np.array_equal(a['observed_hr'],a['denominator']),'non-HR support')
    people = {}
    for i, name in enumerate(NAMES):
        before, after = t['before'][i],t['after'][i]
        q, clones, split = t['qualified'][i],t['clone'][i],t['split'][i]
        check(q==clones+split and 0<=q<=before, 'parent counts')
        def values(obj):
            return {k:obj[k][i] for k in base.keys}
        prune = {k:values(c['pruned'][k]) for k in base.reasons}
        keep = values(c['retained'])
        proposed = values(c['proposed'])
        check(proposed==dict(old=0,clone=clones,split_children=2*split) and
              prune['split_parent']==dict(old=split,clone=0,split_children=0),'birth accounting')
        for k in base.keys:
            check(keep[k]+sum(x[k] for x in prune.values()) == proposed[k]+(before if k=='old' else 0),
                  'point balance')
        check(all(x>=0 for v in [keep,proposed,*prune.values()] for x in v.values()),'negative count')
        check(sum(keep.values())==after and after+sum(prune['capacity_prune'].values())==t['before_cap'][i],
              'retained accounting')
        family = families[name] if families else None
        pairs = split_details(a,z,observations.ACTOR_IDS[i]) if families else None
        if family:
            old=a['retired_uid']<z['next_before']
            own=a['retired_actor_id']==observations.ACTOR_IDS[i]
            check(int((own & old & (a['retired_reason']==2)).sum())==prune['native_prune']['old']
                  and int((own & old & (a['retired_reason']==1)).sum())==split
                  and sum(family['split_parents_by_survivors'])==split, 'retired actor mismatch')
            if not partial:
                check(family['gained_parents']==g['gained'][i] and
                      family['lost_parents']==g['lost'][i],'post-gate attribution')
            check(family['old_cap_cut']==prune['capacity_prune']['old'] and
                  family['kept']==after-keep['old'] and
                  family['split_parents_by_survivors'][0]==pairs['no_child_survived'], 'child ledger')
            for out, reason in [('native_cut','native_prune'),('cap_cut','capacity_prune')]:
                cut = prune[reason]
                check(family[out] == cut['clone']+cut['split_children'],'child cut count')
        evidence = labels[name]
        raw = evidence['raws']
        detail = gate_detail(growth,pre,i,raw,q,split,before,partial) if v else dict(
            raw_qualified=q,repeated=None,eligible=None,selected=None,pre_budget_rgb=None)
        if v:
            check(not any(prune['capacity_prune'].values()),'V capacity eviction')
        total, hr = g['denominator'][i],g['observed_hr_denominator'][i]
        check(0 <= hr <= total and (not v or partial or hr == total),'support totals')
        people[name] = dict(**detail,before=before,after=after,clone=clones,split=split,
            distinct_raw=raw,identity_draws=evidence['count'],body_raws=evidence['body_raws'],
            depth_raws=evidence['depth_raws'],observations=total,observed_hr=hr,
            old_kept=keep['old'],new_kept=after-keep['old'],pruned=prune,split_outcome=pairs,
            post_gate_rgb=None if partial else {k:g[k][i] for k in ('gained','lost')},
            rejected=family['confidence_rejected'] if family else None,
            confidence_uncertain=family['confidence_ambiguous'] if family else None,
            rejected_known=family['confidence_known'] if family else None,
            low_support=(raw<2 or before<=8),old_after_split=before-split,
            split_floor_met=before-split>=min(8,before),
            old_floor_after_all=keep['old']>=min(8,before),lost_vehicle=before>0 and after==0)
    retired=[sum(sum(v) for v in c['pruned'][r].values()) for r in base.reasons]
    check(retired==z['retired'], 'retired totals')
    check(sum(vv['new_kept'] for vv in people.values())==c['surviving_new'],'birth survivors')
    check(sum(vv['clone']+2*vv['split'] for vv in people.values())==z['children'],'birth totals')
    return dict(step=step,window=[start,step],first_hr_record=g['hr_observed_from'],
        gradient_prefix_partial=partial,original_warmup_included=not v and step==600,
        room=room,before=c['before'],after=c['after'],cap=c['cap'],
        lineage_sha256=z['sha256'] if families else None,
        rejected=z['confidence_rejected'],proposed_parents=sum(t['qualified']),
        split_deferred=growth['split_deferred'] if v else None,actors=people)


def scan(arm, files, obs, mode, samples, begin=None, end=None):
    stage = str(files.folder.relative_to(files.job))
    sources, events, pending = {}, [], set()
    # Log order on disk is topology, capacity, steps. Freeze complete step
    # lines first so later auxiliary appends never create a false match.
    def index(name):
        out = {}
        for r in base.stream(files/name,sources):
            check(r['step'] not in out,'duplicate '+name)
            out[r['step']] = r
        return out

    rows = base.stream(files/'steps.jsonl',sources)
    first_row = next(rows,None)
    if first_row is None:
        return dict(path=stage,mode=mode,status='empty_or_missing',first=None,last=None,
                    through=end,events=[],pending=[],sources=sources,closed=False)
    caps, topo = index('capacity.jsonl'),index('topology.jsonl')
    first = first_row['step']
    check(begin is None or first==begin, 'wrong stage start '+stage)
    protocol = files.metadata('effective_protocol.json')
    if protocol:
        check(protocol['start_step']==first-1,'wrong effective protocol')
    if arm=='V':
        bind=files.metadata('growth_binding.json')
        check(bind==dict(method='B6-guarded',draws=obs.draw_sha256,sources=POLICY),'wrong growth binding')
    last = first-1
    count = caps[first]['before'] if first in caps else first_row['dynamic_points']
    initial = count
    uid = frozen = None
    import itertools
    for r in itertools.chain([first_row],rows):
        i,s = r['step'],r['stats']
        check(i==last+1 and (end is None or i<=end) and math.isfinite(r['loss']),'invalid step sequence')
        obs.check(i,r['raw'],r['camera_name'])
        if i>=15000:
            sizes=[r['static_points'],r['dynamic_points']]
            check(frozen is None or sizes==frozen,'post-15K topology')
            frozen=sizes
        if mode=='formal':
            check(i not in samples,'duplicate formal steps')
            samples[i]=json.dumps([r[k] for k in DRAWS],allow_nan=False).encode()+b'\n'
        check(s['rgb_phase']==('R' if i<=2000 else 'SH'),'wrong phase')
        check(s['grid_arm']=='B6' and s['rgb_first_960']==500 and
              [s['rgb_width'],s['rgb_height']]==([480,320] if i<500 else [960,640]) and
              [s['geometry_width'],s['geometry_height']]==[480,320],'wrong grid')
        if arm=='V' and i==500:
            check(s['warmup_observations']>=0,'missing warmup reset')
        limit=capacity(i)
        active=i<15000 and count<limit
        due=active and i>500 and i%100==0
        if 500<=i<15000:
            check(s['dynamic_collecting']==active,'incorrect evidence window')
        c=caps.get(i)
        logged=i==first or i in (5001,10001,12501) or (i<=15000 and i%100==0)
        if c is not None:
            check(logged, 'extra capacity row')
            check(c['event']==due and c['collecting']==active and c['cap']==limit and
                  c['before']==count and c['after']==r['dynamic_points'],'capacity calendar')
        elif logged:
            pending.add(i)
        if due:
            if not c or i not in topo or 'vehicle_lineage' not in s or 'dynamic_grid_window' not in s:
                pending.add(i)
                uid=None
            else:
                ev=event(arm,files,r,c,topo[i],obs)
                if not ev['lineage_sha256']:
                    pending.add(i)
                if uid is not None:
                    check(uid==c['uid_before'],'UID continuity')
                uid=c['uid_after']
                events.append(ev)
        else:
            check(i not in topo and 'vehicle_lineage' not in s and 'growth_policy' not in s
                  and r['dynamic_points']==count, 'unexpected topology')
        count=r['dynamic_points']
        check(0<count<=limit,'wrong point count')
        last=i
    pending.update(k for k in set(caps)|set(topo) if k>last)
    done=files.metadata('finished.json')
    tail=any(x and x['partial_tail'] for x in sources.values())
    closed=bool(done and done['step']==last and not tail and not pending and (not end or end==last))
    if closed:
        check(done['status']=='TRAIN_CHECKPOINT_COMPLETE' and
              done['counters']['optimizer_updates']==last,'bad completion receipt')
        if mode=='formal':
            check(not done['counters']['smoke'] and done['phase'] in ('warmup','formal'),
                  'engineering log passed as formal')
    return dict(path=stage,mode=mode,status='closed' if closed else 'partial',
                first=first,last=last,through=end,before=initial,after=count,
                events=events,pending=sorted(pending),partial_tail=tail,sources=sources,
                archived_inputs=files.remote,closed=closed,frozen=frozen)


def verify_receipt(arm,files,leg,parent):
    end=leg['through']
    if end<=5000:
        p=files.resolve(files.folder.parent/'complete.json')
    else:
        p=files.resolve(files.folder.parent/'receipt.json')
    if not p.is_file():
        return None
    blob=p.read_bytes()
    d=json.loads(blob)
    if end<=5000:
        check(d['status']=='TRAINING_AND_COLD_EXPORT_VERIFIED' and
              d['name']==arm+'05' and d['training_updates']==5000,'5K receipt')
        ref=d['first' if end==2000 else 'second']
        grid=d['changes']['grid'][files.folder.name]
        log=grid['steps_sha']
        check(grid['cap_sha']==leg['sources']['capacity.jsonl']['prefix_sha256'], 'capacity hash')
        if end==5000:
            check(d['sha256']==ref['sha256'] and ref['restored']['parent']==d['first']['sha256'],
                  'wrong R to SH state')
    else:
        ref=d
        log=d['log']
        if end>=15000:
            check(d['topology_after_15k']==leg['frozen'],'15K topology receipt')
        check(d['status']=='Z_TRAIN_COMPLETE' and d['kind']=='formal','formal receipt')
        if parent is not None:
            check(d['parent']==parent, 'parent chain did not match')
    check(ref['first']==leg['first'] and ref['last']==end and ref['updates']==end-leg['first']+1 and
          log==leg['sources']['steps.jsonl']['prefix_sha256'], 'log does not match receipt')
    leg['receipt_sha256']=sha(blob)
    return ref['sha256']


def trajectory(arm,obs,cloud):
    job=JOBS[arm]
    legs,samples,targets=[],{},{}
    previous=0
    complete=True
    parent=None
    state=frozen=None
    for end in LIMITS:
        folder=(job/(arm+'05')/'job'/('formal_R' if end==2000 else 'formal_SH')
                if end<=5000 else job/'scale_z'/str(end)/'run')
        archive=(folder.parent.parent if end<=5000 else folder.parent)/'archive.json'
        files=Evidence(job,folder,archive,cloud)
        leg=scan(arm,files,obs,'formal',samples,previous+1,end)
        legs.append(leg)
        if leg['closed']:
            if end>=15000:
                check(frozen is None or leg['frozen']==frozen, 'topology drift after 15K')
                frozen=leg['frozen']
            if state is not None:
                check(leg['before']==state, 'point count discontinuity')
            state=leg['after']
            parent=verify_receipt(arm,files,leg,parent)
        else:
            state=parent=None
        complete=complete and leg['closed'] and parent is not None
        if end in REFERENCE:
            trace=sha(b''.join(samples[i] for i in range(1,end+1))) if complete else None
            check(not complete or trace==REFERENCE[end], 'formal draw digest')
            targets[str(end)]=dict(complete=complete,checkpoint_sha256=parent if complete else None,
                trace_sha256=trace)
        previous=end
    for phase in ('test_R','replay','test_SH'):
        p=job/'test/job'/phase
        f=Evidence(job,p,job/'test/archive.json',cloud)
        if (f/'steps.jsonl').is_file():
            legs.append(scan(arm,f,obs,'replay' if phase=='replay' else 'engineering',{}))
    for p in sorted((job/'scale_z/engineering').glob('*/*')):
        if not p.is_dir() or not p.name.endswith(('_smoke','_replay')):
            continue
        f=Evidence(job,p/'run',p/'archive.json',cloud)
        if (f/'steps.jsonl').is_file():
            legs.append(scan(arm,f,obs,'replay' if p.name.endswith('_replay') else 'engineering',{}))
    return legs,samples,targets


def totals(ev):
    actors=ev['actors']
    def cuts(reason):
        return {k:sum(a['pruned'][reason][k] for a in actors.values()) for k in base.keys}
    gates={k:sum(a[k] for a in actors.values()) if all(a[k] is not None for a in actors.values()) else None
           for k in ('raw_qualified','repeated','eligible','selected')}
    rgb=({k:sum(a['pre_budget_rgb'][k] for a in actors.values()) for k in ('gained','lost','no_rgb')}
         if all(a['pre_budget_rgb'] for a in actors.values()) else None)
    return dict(step=ev['step'],gates=gates,pre_budget_rgb=rgb,parents=ev['proposed_parents'],native=cuts('native_prune'),
                capacity=cuts('capacity_prune'),split_retired=cuts('split_parent')['old'],
                confidence_rejected=ev['rejected'],double_rejected=(sum(
                    a['split_outcome']['both_confidence_rejected'] for a in actors.values())
                    if ev['lineage_sha256'] else None),
                low_support=[k for k,a in actors.items() if a['low_support']],
                low_raw_growth=[k for k,a in actors.items() if a['distinct_raw']<2 and a['clone']+a['split']],
                split_floor_missed=[k for k,a in actors.items() if not a['split_floor_met']],
                floor_missed=[k for k,a in actors.items() if not a['old_floor_after_all']],
                lost=[k for k,a in actors.items() if a['lost_vehicle']])


def align(legs, samples):
    combined={}; digest={}
    for arm in JOBS:
        combined[arm]={e['step']:e for leg in legs[arm] if leg['mode']=='formal' for e in leg['events']}
        digest[arm]=sha(b''.join(samples[arm][i] for i in sorted(samples[arm])))
    shared=sorted(set(samples['U']) & set(samples['V']))
    check(all(samples['U'][i]==samples['V'][i] for i in shared),'unpaired draw sequence')
    def status(arm,step):
        if step not in samples[arm]:
            return 'step_unavailable'
        if any(step in l['pending'] for l in legs[arm] if l['mode']=='formal'):
            return 'pending_or_missing_ledger'
        return 'observed' if step in combined[arm] else 'no_event'
    steps=set().union(*(x.keys() for x in combined.values()))
    steps.update(i for arm in JOBS for l in legs[arm] if l['mode']=='formal'
                 for i in l['pending'] if i>=600 and i<15000 and i%100==0)
    return dict(same_step_set=samples['U'].keys()==samples['V'].keys(),shared_draws=len(shared),
                trace_sha256=digest,events=[dict(step=i,U=status('U',i),V=status('V',i))
                                             for i in sorted(steps)])


def report():
    disks=mounts()
    obs=observations.load()
    legs,samples,targets={},{},{}
    for arm in JOBS:
        legs[arm],samples[arm],targets[arm]=trajectory(arm,obs,disks[str(CLOUD)]['fs']=='fuse.s3fs')
    receipt=dict(schema=1,script=sha(Path(__file__).read_bytes()),observations=obs.sha256,
                 audit_b6=sha(Path(base.__file__).read_bytes()),policy=POLICY,
                 formal_steps={arm:len(samples[arm]) for arm in JOBS},milestones=targets,
                 comparison=align(legs,samples),stages={},disks=disks,
                 low_space=any(x['free']<10_000_000_000 for x in disks.values()))
    for arm in JOBS:
        receipt['stages'][arm]=[dict(path=l['path'],mode=l['mode'],last=l['last'],status=l['status'],
             partial_tail=l.get('partial_tail',any(x and x['partial_tail'] for x in l['sources'].values())),
             pending=l['pending'],events=[totals(e) for e in l['events']]) for l in legs[arm]]
    return dict(receipt=receipt,legs=legs,definitions=dict(
        closed='Complete step prefix and event ledger. Milestones additionally require formal receipts and matched log hashes, not image quality acceptance.',
        window='Inclusive high-resolution window. U600 also includes low-resolution gradient history. V first resets at 500.',
        low_support='Fewer than two distinct identity raw instants in this window or population at most eight. Label counts are opportunities, not visibility.',
        floor='Split protection limits split retirements. Native pruning can independently leave fewer than min(8,before) old points.',
        double_rejected='Both split children explicitly rejected by confidence. Unknown flags are reported separately; confidence is a subset of native pruning.',
        attribution='pre_budget_rgb measures V before selection. No counterfactual estimate for incomplete restored windows. U has no policy fields.',
        missing='An unavailable step, missing ledger and observed step without topology are different. Engineering runs never count as formal.'))



def self_test():
    """In-memory V first-window split, rejection and incomplete writer fixtures."""
    from unittest.mock import patch
    obs=observations.load()
    names=list(NAMES)
    def first(x):
        return [x]+[0]*(len(names)-1)
    before=[9]*len(names)
    before[-1]=7
    after=before.copy()
    after[0]-=1
    n=sum(before)
    def blocks(old=None,children=0):
        return dict(old=first(0) if old is None else old,clone=first(0),split_children=first(children))
    distinct=[obs.at(600,start=500)[name]['raws'] for name in names]
    a=observations.ACTOR_IDS[0]
    uid=np.array([3],dtype='<i8')
    growth=dict(method='B6-guarded',actors=names,first=500,last=600,room=1,distinct_raw=distinct,
                raw_qualified=first(3),repeated=first(2),eligible=first(2),selected=first(1),
                split=first(1),split_deferred=0,admitted_uid_sha256=sha(uid.tobytes()))
    grid=dict(actors=names,qualified=first(1),denominator=first(6),observed_hr_denominator=first(6),
              partial_after_restore=False,hr_observed_from=500,gained=first(0),lost=first(0))
    pre=dict(no_rgb=first(3),gained=first(1),lost=first(1))
    counts=dict(before=n,after=n-1,confidence_rejected=2,uid_before='a',uid_after='b')
    z=dict(**counts,next_before=n,next_after=n+2,clones=0,children=2,split_parents=1,retired=[1,2,0],
           gained_kept=0,partial_after_restore=False,hr_observed_from=500,sha256='mock')
    row=dict(step=600,dynamic_points=n-1,stats=dict(growth_policy=growth,pre_budget_rgb=pre,
             vehicle_lineage=z,dynamic_grid_window=grid))
    topo=dict(before=before,after=after,actors=names,qualified=first(1),clone=first(0),
              split=first(1),before_cap=after)
    c=dict(**counts,actors=names,cap=n+1,denominator=6,denom_after=0,qualified=first(1),surviving_new=0,
           proposed=blocks(children=2),retained=blocks(after),next_uid_before=n,next_uid_after=n+2,
           pruned=dict(split_parent=blocks(first(1)),native_prune=blocks(children=2),capacity_prune=blocks()))
    ledger=dict(parent_uid=[3,3],child_uid=[n,n+1],actor_id=[a,a],denominator=[2,2],observed_hr=[2,2],
                split=[1,1],confidence_rejected=[1,1],outcome=[2,2],gained=[0,0],lost_actor_id=[],
                retired_uid=[3,n,n+1],retired_reason=[1,2,2],retired_actor_id=[a,a,a])
    def run():
        return event('V',None,row,c,topo,obs)
    with patch.object(base,'load_ledger',return_value={k:np.asarray(v) for k,v in ledger.items()}):
        ev=run()
        t=totals(ev)
        check(t['double_rejected']==1 and t['pre_budget_rgb']['no_rgb']==3
              and not t['floor_missed'] and ev['window']==[500,600],'synthetic event')
        for obj,k,bad in ((growth,'first',501),(growth,'distinct_raw',first(0)),
                          (pre,'gained',first(2)),(growth,'selected',first(0))):
            original=obj[k]
            obj[k]=bad
            try:
                run()
            except ValueError:
                pass
            else:
                raise AssertionError('undetected corruption of '+k)
            finally:
                obj[k]=original
    a=align(dict(U=[],V=[dict(mode='formal',events=[ev],pending=[])]),dict(U={},V={600:b'x'}))
    check(not a['same_step_set'] and a['events'][0]['U']=='step_unavailable','unequal traces')
    import io
    from types import SimpleNamespace
    data=b'{"step":1}\n{"step":'
    src={}
    buf=io.BytesIO(data)
    buf.fileno=lambda: -1
    f=SimpleNamespace(name='mock',open=lambda mode:buf,is_file=lambda:True)
    with patch.object(os,'fstat',return_value=SimpleNamespace(st_size=len(data))):
        rows=list(base.stream(f,src))
    check(rows==[dict(step=1)] and src['mock']['partial_tail'],'unfinished log')
    return dict(status='synthetic_pass',window=ev['window'],double_rejected=t['double_rejected'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json',action='store_true',help='include per-actor and source details')
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--require',choices=['10000','25000'],help='require both formal runs')
    group.add_argument('--self-test',action='store_true',help='in-memory fixtures only')
    args=parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test()))
        return 0
    result=report()
    receipt=result['receipt']
    print(json.dumps(result if args.json else receipt,allow_nan=False,separators=(',',':')))
    if args.require and not all(receipt['milestones'][a][args.require]['complete'] for a in JOBS):
        return 2
    return 0


if __name__=='__main__':
    raise SystemExit(main())
