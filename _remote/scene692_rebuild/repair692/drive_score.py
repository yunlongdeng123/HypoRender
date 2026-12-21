"""Score only after observations have passed through a complete policy process."""
from statistics import mean

import numpy as np

from drive_sensor import ARMS, E, OUT, SOURCE, TIMES, read, require
import score


def evaluation_context():
    sensor=read(OUT/'sensors.json')['rows']
    source,rows,poses,_,_=score.scene(score.DATA/'t692')
    clock=read(E/'clocks.json')
    require(clock['source']==source['sha256']==SOURCE,'scoring scene')
    times=np.asarray(clock['front_s'])
    samples={}
    for raw in TIMES[2:]:
        pkt=sensor[str(raw)]
        if times[raw]+pkt['age_s']['FRONT']+3 < times[-1]:
            samples[raw]=score.sample(raw,pkt,rows,times,poses)
    require(list(samples)==list(range(15,166,5)),'three-second support')
    return samples


def nearest(det,point):
    choices=[]
    for i in det['pedestrians']:
        require(det['labels'][i]==8,'pedestrian class')
        distance=np.linalg.norm(np.array(det['centres_ego_xy'][i])-point)
        choices.append(dict(distance_m=float(distance),score=float(det['scores'][i]),index=i))
    valid=[x for x in choices if x['score']>=.3]
    closest=min(valid,key=lambda x:x['distance_m'],default=None)
    return dict(total=len(choices),above_threshold=len(valid),nearest=closest,
                within_2m=closest is not None and closest['distance_m']<=2.)


def trial(prediction,context):
    rows=[]
    for entry in prediction['steps'][2:]:
        n=entry['raw']
        if n not in context:
            continue
        metadata,check,speed,gt=context[n]
        waypoints=np.asarray(entry['xy'])
        bounded,controls=score.track(speed,waypoints)
        facts=check(bounded)
        error=np.linalg.norm(waypoints-gt,axis=-1)
        row=dict(raw=n,log_ade_m=float(error.mean()),log_fde_m=float(error[-1]),
                 gap_m=facts['min_gap'],contact_s=facts['contact_s'],first_acceleration=controls['a0'],
                 first_error=controls['first_error'],tracking_error=controls['tracking_error'],
                 feasible=controls['first_error']<=.5 and controls['tracking_error']<=1.,
                 target=nearest(entry['detections'],metadata['ped'][0][:2]))
        if 'tracks' in entry:
            row['tracked_target']=nearest(entry['tracks'],metadata['ped'][0][:2])
        if 'pre_optimizer_xy' in entry:
            row['optimizer_first_shift']=float(np.linalg.norm(waypoints[0]-entry['pre_optimizer_xy'][0]))
        rows.append(row)
    require(len(rows)==31,'bounded evaluation')
    return dict(decisions=len(prediction['steps'])-2,scored=len(rows),
                log_ade_m=mean(r['log_ade_m'] for r in rows),log_fde_m=mean(r['log_fde_m'] for r in rows),
                min_gap_m=min(r['gap_m'] for r in rows),contact_raw=[r['raw'] for r in rows if r['contact_s'] is not None],
                infeasible_raw=[r['raw'] for r in rows if not r['feasible']],
                candidate_nearby=sum(r['target']['within_2m'] for r in rows),rows=rows)


def effect(left,right):
    rows=[]
    for a,b in zip(left['steps'][2:],right['steps'][2:]):
        require(a['raw']==b['raw'] and a['state_sha256']==b['state_sha256'],'unpaired inputs')
        d=np.linalg.norm(np.asarray(a['xy'])-np.asarray(b['xy']),axis=-1)
        rows.append(dict(raw=a['raw'],mean_m=float(d.mean()),last_m=float(d[-1]),first_m=float(d[0]),
                         end_forward_delta=float(a['xy'][-1][0]-b['xy'][-1][0])))
    require(len(rows)==37,'paired decisions')
    return dict(mean_m=mean(r['mean_m'] for r in rows),last_m=mean(r['last_m'] for r in rows),
                max_m=max(r['mean_m'] for r in rows),rows=rows)


def summary(models):
    context=evaluation_context()
    scores={}
    for model,runs in models.items():
        scores[model]=dict(arms={a:trial(runs[a],context) for a in ARMS},
                           changes={a+'-vs-'+b:effect(runs[a],runs[b]) for a,b in
                                    [('native','camera'),('recam','camera'),('recam','native')]})
    return dict(results=scores,sampling_hz=2,history=TIMES[:2],decision_raw=TIMES[2:],
                scored_raw=list(context),unscored_future_missing=TIMES[-6:],
                physics=score.PHYS,offline=True,closed_loop=False,applied_actions=0,
                detection_proxy='Class 8 score >= 0.30 and centre within 2m of target. Not a verified track association.',
                reference='Measured ego state at each exposure. Contacts only in bounded 3s projections, never fed back.',
                recorded_contact_raw=[n for n,x in context.items() if x[0]['log']['contact_s'] is not None])
