"""Determine if last-step clones materially affect the raw069 road diagnostic."""
from road_sparse import *
import z1_follow as z
def main():
    ref=read(HERE/'road_sparse.json')
    assert ref['script']==sha(HERE/'road_sparse.py') and ref['capture']==sha(HERE.parent/'records/road.json')
    parts=inputs()
    special=read(HERE/'results/Z05.json')['top'][0]['uid0']
    signature_loader=types.FunctionType(z.load_state.__code__,dict(vars(z),families=np.array([special])))
    state=signature_loader(z.z5,5000)
    assert state['digest']==ref['checkpoints'][1]
    a=dict(xyz=state['x'],lineage=state['root'],sd=np.exp(state['s'])/fac,op=expit(state['op']),
        q=state['q'],uid=state['uid'],birth=state['birth'])
    hits={}
    views={(v['raw'],v['camera']):v for v in read(read(R1/'config_C.json')['front3_views'])}
    target=np.flatnonzero(a['lineage']==special)
    for j in [1,3]:
        part=parts[69,j];p,K,rot=camera('Z05',a,views,69,j)
        h,ray,w,tile,depth=splats(a,(p,K,rot),np.c_[part['x'],part['y']])
        cut=tile&(a['lineage'][h]==special)
        assert np.all((depth[cut]<=10)&(2*depth[cut]<=part['z'][ray[cut]]))
        ids=np.unique(h[cut])
        hits[j]=ids
    same=np.intersect1d(hits[1],hits[3])
    u=a['uid'];b=a['birth'];late=b==5000
    upper=u[late&(a['sd'].max(1)*fac<.01/1.6*(1.-1e-5))].max(initial=-1)
    active=np.union1d(hits[1],hits[3])
    parents=[];children=[];evidence=[]
    for idx in active[late[active]]:
        sig=state['signature'][int(idx)]
        peers=[i for i in target if not late[i] and state['signature'][int(i)]==sig]
        row=dict(child=int(u[idx]),older_matches=u[peers].tolist(),in_clone_prefix=bool(u[idx]<=upper),
            visible=[j for j in [1,3] if idx in hits[j]],signature=sig)
        if len(peers)==1 and u[idx]<=upper:
            par=peers[0];parents.append(par);children.append(idx)
            row.update(parent=int(u[par]),born=int(b[par]),in_both=bool(par in same and idx in same),
                metric_sigma_axes=a['sd'][idx].tolist(),opacity=float(a['op'][idx]),center=world(a['xyz'][idx]).tolist())
        evidence.append(row)
    print('hits',u[hits[1]],u[hits[3]],'n confirmed pairs',len(children),flush=True)
    result={}
    for key,drop in [('last_step_only',children),('all_matched_pairs',parents+children)]:
        current=a.copy();current['op']=a['op'].copy();current['op'][drop]=0
        items=[]
        for j in [1,3]:
            part=parts[69,j]
            alpha,err=evaluate(current,camera('Z05',current,views,69,j),part,special)[0]['all']
            items.append(dict(part,a=np.stack((part['a'][:,0],alpha),1),dz=np.stack((part['dz'][:,0],err),1)))
        old=flags(parts[69,1])&flags(parts[69,3]);new=flags(items[0])&flags(items[1])
        score=d.cross(*items)
        result[key]=dict(raw69=score,z05_recovered_lost=int((old[:,0]&~old[:,1]&new[:,1]).sum()),
                         z05_additional_fail=int((old[:,1]&~new[:,1]).sum()),z05_new_pass=int((~old[:,1]&new[:,1]).sum()))
    record=dict(script=sha(__file__),prior=sha(HERE/'road_sparse.json'),signatures=sha(HERE/'z1_follow.py'),
        checkpoint=state['digest'],target=special,source_total=len(target),contributors={str(k):u[v].tolist() for k,v in hits.items()},
        matched_pairs=evidence,raw69_sensitivity=result,notes=['Source identified in vehicle packets and diagnosed on held-out road rays, never a training selection.',
        'A clone pair requires one exact older match in its lineage, all raw trainable arrays including SH and time, and UID bounded by the last sub-split-floor newcomer. No lineage-wide parameter changes.',
        'Only raw069 in-memory static optical-depth replays. Drops are a fixed UID set in both cameras, chosen after diagnosis; not a deployment filter and not a prediction of retraining.'])
    print(result,flush=True)
    with (HERE/'road_uid.json').open('x') as f:json.dump(record,f,indent=1,allow_nan=False);f.write('\n')
if __name__=='__main__':main()
