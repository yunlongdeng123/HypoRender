"""Escalate only if quality tests fail. Never use a repaired frame as a donor."""
from copy import deepcopy
from selection import (A,P,q,t,v,e,np,Image,G,strict,scene,read_rgb,compose,folder,save,judge,evaluate,SOURCE,source)
from smoke import prepare, run
from extend import cab
import itertools

def targets(audit,raws):
    ids=set(audit['bad'])
    for pair in audit['after_pairs']:
        i=pair['raw']
        if i==57 and pair['patch']>G['boundary_56_57']:
            ids.add(i)
        if pair.get('aligned',0)>G['p95_aligned'] or ('target' in audit['errors'] and i in (101,102,103)):
            ids.update([i-1,i])
        if 'stable_control' in audit['errors'] and pair.get('control') and pair['aligned']>4:
            ids.update([i-1,i])
    return sorted(ids.intersection(raws))

def variant(dst,ids,amount=1.):
    M=deepcopy(prepare(A/(dst.name+'_base'),ids))
    M['task_id']=dst.name
    ref=M['references']['a20']
    q.link(SOURCE/ref,dst/ref)
    for j in M['jobs']:
        i=j['raw']
        stored=j['diagnostic_transform']
        scale=amount*stored['scale']
        orig=Image.fromarray(e.NATIVE[i])
        x,y,r,b=orig.getchannel('A').getbbox()
        center=np.array([x+r,y+b])*.5
        extent=np.array([240.,160.])/scale
        box=np.concatenate([center-extent,center+extent])
        assert 0<=box[0]<=x and 0<=box[1]<=y and r<=box[2]<=480 and b<=box[3]<=320,(i,box)
        path=dst/j['primary']
        path.parent.mkdir(exist_ok=True,parents=True)
        im=orig.resize((480,320),Image.Resampling.LANCZOS,box=tuple(box))
        if path.exists():
            assert np.array_equal(v.rgba(path),np.array(im))
        else:
            im.save(path)
        j['diagnostic_transform']=dict(scale=scale,shift=((.5-box[:2])*scale-.5).tolist(),box=box.tolist(),
            center_alpha_bbox=center.tolist(),original_primary_sha256=stored['original_primary_sha256'])
        j['new_source_binding']['primary_sha256']=q.sha(path)
    if (dst/'manifest.json').exists():
        assert q.read(dst/'manifest.json')==M
    else:
        save(dst/'manifest.json',M)
    return M

def dp(rows,alts):
    # Minimize changes to passing results. Penalize temporal spikes over 5 gray levels.
    eligible={i:[r for r in [base,alts.get(i)] if r and strict(r)] for i,base in rows.items()}
    result=rows.copy()
    for _,g in itertools.groupby(enumerate(sorted(i for i,L in eligible.items() if L)),lambda z:z[1]-z[0]):
        segment=[i for _,i in g]
        paths=[(0.,[],None)]
        for i in segment:
            updated=[]
            for r in eligible[i]:
                frame=e.body_crop(read_rgb(r),i)
                def cost(prior):
                    d=e.mae(frame,prior[2]) if prior[2] is not None else 0.
                    jump=max(0.,d-5.)**2
                    if i==57:
                        boundary=e.mae(read_rgb(r)[183:205,220:262],read_rgb(source(56))[183:205,220:262])
                        jump+=max(0.,boundary-7.)**2
                    return prior[0]+d+jump+float(r is not rows[i])
                best=min(paths,key=cost)
                updated.append((cost(best),best[1]+[r],frame))
            paths=updated
        best=min(paths,key=lambda item:item[0])
        result.update(zip(segment,best[1]))
    return result

def medoid(pool,i,label):
    target=e.NATIVE[i]
    landmarks=np.asarray(e.ROWS[i]['lamps'])
    span=e.ROWS[i]['span']
    cand={}
    for j in sorted(pool,key=lambda j:abs(i-j)):
        row=pool[j]
        if not strict(row) or row['kind'] not in ('canonical','matched') or 'call' not in row or i==j:
            continue
        if abs(i-j)>15 or abs(np.log(e.ROWS[j]['span']/span))>np.log(1.10) or e.mae(cab(i),cab(j))>12:
            continue
        try:
            raw,_=v.cutout(v.rgba(row['call']))
            lights,_=v.landmarks(raw)
            x=lights-lights.mean(0)
            gain=float((x*(landmarks-landmarks.mean(0))).sum()/np.square(x).sum())
            shift=landmarks.mean(0)-gain*lights.mean(0)
            err=float(np.linalg.norm(gain*lights+shift-landmarks,axis=1).mean())
            if err>=G['fit_px'] or not .04<gain<1.:
                continue
            warped=v.warp(raw,gain,shift)
            merged,check=v.keep_source_upper(target,warped)
            if not strict(dict(features=t.features(merged,target),fit=err)):
                continue
            cand[j]=(warped,merged,err)
        except ValueError:
            continue
        if len(cand)>=6 and min(cand)<i<max(cand):
            break
    if len(cand)<3 or not min(cand)<i<max(cand):
        return None
    scores=e.measure_consensus(i,[item[1] for item in cand.values()])
    pick=list(cand)[int(np.argmin(scores))]
    warped,_,err=cand[pick]
    rec=dict(raw=i,kind='hard',anchor=pick,candidates=list(cand),scores=scores.tolist(),fit=err,
        anchor_output_sha256=pool[pick]['output_sha256'],source_call=pool[pick]['call'])
    return compose(rec,warped,label)

def decide(rows,scope,lock):
    full=scope=='full'
    requested=sorted(rows)
    allrounds=[]
    def record(label):
        evidence=judge(rows,requested,full)
        evidence.update(method=label,raws=requested)
        save(A/'rounds'/(scope+'_'+label+'.json'),evidence)
        allrounds.append(evidence)
        print('TRIAL',scope,label,evidence['passed'],evidence['errors'],evidence['bad'],evidence['after'],flush=True)
        return evidence
    audit=record('canonical')
    for name,amount in [('matched',1.),('smaller',.90)]:
        if audit['passed']:
            break
        ids=targets(audit,requested)
        if not ids:
            break
        dst=A/(scope+'_'+name)
        variant(dst,ids,amount)
        if len(evaluate(dst,'matched'))!=len(ids):
            run(dst,ids,lock)
        alts=evaluate(dst,'matched')
        assert sorted(alts)==ids
        rows=dp(rows,alts)
        audit=record(name)
    if not audit['passed']:
        ids=targets(audit,requested)
        pool={i:r for i,r in rows.items() if i not in ids}
        hard={}
        for i in ids:
            pick=medoid(pool,i,scope+'_medoid')
            if pick:
                hard[i]=pick
        if hard:
            rows=dp(rows,hard)
            audit=record('medoid')
    save(A/(scope+'_decision.json'),dict(rounds=allrounds,rows=list(rows.values()),passed=audit['passed']))
    return rows,audit
