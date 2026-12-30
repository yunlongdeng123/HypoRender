"""CPU-only, fail-closed project checks shared by dataset builders and training jobs."""
from __future__ import annotations
import hashlib,json,math
from pathlib import Path
from collections import Counter
SCHEMA="hyporender.instance-quality.v1"
# Scene policy, not a universal claim about the quality of a segmentation model.
DEFAULTS=dict(min_visible=20,persistent_views=3,min_paired=30,max_conflict=.10,core_foreign=8)
class QualityError(RuntimeError):pass

def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False,
        separators=(',',':')).encode()).hexdigest()

def check_views(rows,raws,cameras,actors):
    """Validate complete observations and the one-to-one 3D track dictionary."""
    rows,raws,cameras=list(rows),list(raws),list(cameras)
    pairs=[(r['raw'],r['camera']) for r in rows]
    want={(i,c) for i in raws for c in cameras}
    issues=[]
    if not want or len(want)!=len(raws)*len(cameras) or len(want)!=len(pairs) or set(pairs)!=want or not all(r.get('train') is True for r in rows):
        issues.append(issue('VIEW_COVERAGE','block','Unexpected, missing, duplicated or excluded camera times.'))
    if not actors or len(set(actors.values()))!=len(actors) or any(type(a) is not int or a not in range(1,255)
                or not isinstance(t,str) or not t.strip() for a,t in actors.items()):
        issues.append(issue('TRACK_MAP','block','Actor codes must be unique and mapped one to one to nonempty tracks.'))
    return issues

def issue(code,severity,detail,**kwargs):
    return dict(code=code,severity=severity,detail=detail,**kwargs)

def validate_initial_points(source_ids,owners,actors,expected,static_ok=None):
    """Streamable per-source-scan check before constructing a Gaussian seed.
    A caller must group all point owners belonging to one scan in the same call.
    expected: per-point verified owner or 255 for unresolved identity.
    """
    if not (len(source_ids)==len(owners)==len(expected)) or not len(owners):
        raise QualityError('Missing or inconsistent initialization point arrays')
    if static_ok is not None and len(static_ok)!=len(owners):raise QualityError('Bad static eligibility')
    allowed=set(actors)|{0};seen={};counts=Counter()
    for i,(key,a,b) in enumerate(zip(source_ids,owners,expected)):
        if a not in allowed or b not in allowed or a!=b:counts['SEED_OWNER']+=1
        if a==0 and (static_ok is None or not static_ok[i]):counts['STATIC_FOREGROUND']+=1
        if key is None or key=='' or (isinstance(key,(int,float)) and (key<0 or not math.isfinite(key))):
            counts['NO_POINT_SOURCE']+=1
        elif key in seen:counts['SHARED_SOURCE']+=1
        else:seen[key]=a
    return [issue(code,'block','Source-scan point ownership failed',count=n) for code,n in sorted(counts.items())]

def observation_findings(all_tracks,per_view,core_views,policy=None):
    cfg=DEFAULTS if policy is None else policy
    if not all_tracks or not per_view or set(per_view)!=set(core_views):raise QualityError('Missing visibility evidence')
    findings=[]
    for tag,m in sorted(all_tracks.items()):
        p=m['pairs']
        if not (0<=p['both']<=p['n'] and 0<=p['conflict']<=p['n']-p['both'] and 0<=m['hit']<=m['n']):
            raise QualityError('Invalid return counts: '+tag)
        if p['n']>=cfg['min_paired'] and p['conflict']/p['n']>=cfg['max_conflict']:
            findings.append(issue('CROSS_CAMERA_ID','block','The same visible returns are assigned conflicting IDs.',
                     actor=tag,count=p['conflict'],total=p['n']))
        if m['n']<cfg['min_visible']:
            findings.append(issue('SPARSE_ACTOR','review','Insufficient measured returns for a reliable verdict.',actor=tag,count=m['n']))
        by_cam={}
        for key,views in per_view.items():
            raw,cam=map(int,key.split('_'))
            v=views.get(tag,{})
            if v.get('n',0)>=cfg['min_visible'] and not v.get('hit',0):
                by_cam.setdefault(('VISIBLE_WITHOUT_LABEL',cam),[]).append(raw)
            if core_views[key].get(tag,{}).get('fp',0)>=cfg['core_foreign']:
                by_cam.setdefault(('CORE_OTHER_TRACK',cam),[]).append(raw)
        for (code,cam),times in by_cam.items():
            groups=[]
            for i in sorted(times):
                if groups and groups[-1][-1]+1==i:groups[-1].append(i)
                else:groups.append([i])
            long=[g for g in groups if len(g)>=cfg['persistent_views']]
            if long:findings.append(issue(code,'block','Repeated conflicts with visible returns.',actor=tag,camera=cam,
                       intervals=[[g[0],g[-1]] for g in long],count=sum(map(len,long))))
    return findings

def decide(scene,bindings,findings):
    required=['inputs','policy','projection','labels','initialization','scoring','code']
    if not isinstance(scene,str) or not scene:raise QualityError('Scene identifier missing')
    if set(bindings)!=set(required) or any(not isinstance(s,str) or len(s)!=64 or
        any(c not in '0123456789abcdef' for c in s) for s in bindings.values()):
        raise QualityError('Missing or malformed evidence digest')
    if not isinstance(findings,list) or any(f.get('severity') not in ('block','review','info') or
            not f.get('code') or not f.get('detail') for f in findings):raise QualityError('Bad evidence')
    return dict(schema=SCHEMA,scene=scene,bindings=bindings,findings=findings,
                status='BLOCK' if any(f['severity']=='block' for f in findings) else 'PASS')

def require(current,receipt,stage):
    """Require a fresh independently recomputed decision, not just a PASS flag."""
    if not stage or not isinstance(receipt,dict):raise QualityError('Missing gate receipt')
    verified=decide(current['scene'],current['bindings'],current['findings'])
    if current!=verified or current!=receipt:raise QualityError('Stale data, code, findings or policy. Re-run the gate.')
    if verified['status']!='PASS':
        details=','.join(x['code']+('/'+x['actor'] if 'actor' in x else '') for x in verified['findings'] if x['severity']=='block')
        raise QualityError(stage+' blocked: '+details)
    return digest(verified)
