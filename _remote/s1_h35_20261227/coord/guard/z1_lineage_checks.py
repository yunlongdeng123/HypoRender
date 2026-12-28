"""Audit uniquely matched ordinary copies at the last two accessible post-2K events."""
from z1_follow import *
from collections import defaultdict
def check():
    side_gate()
    path=HERE/'z1_follow_Z05.json'
    old=read(path)
    assert old['script']==sha(HERE/'z1_follow.py') and old['selection']==MET['mask_sha']
    matched=[];observations=[]
    for step,ck,ref in [(4000,z5.parent/'rolling/step_004000.pt',old['intermediate']),(5000,z5,old['snapshot'])]:
        a=load_state(ck,step)
        assert a['digest']==ref['checkpoint']
        u,r=a['uid'],a['root'];last=a['birth']==step
        upper=u[last&(np.exp(a['s'].max(1))<.01/1.6*(1-1.e-5))].max(initial=-1)
        ix=np.flatnonzero(last&(u<=upper)&np.isin(r,families))
        same=0;unique=0
        for child in ix:
            peers=[i for i in np.flatnonzero((r==r[child])&~last) if a['signature'][int(i)]==a['signature'][int(child)]]
            same+=int(bool(peers))
            if len(peers)!=1 or u[peers[0]] not in watch:continue
            parent=peers[0];unique+=1
            matched.append(dict(step=step,source=int(r[child]),parent=int(u[parent]),new=int(u[child]),
                full_signature=a['signature'][int(child)]))
        expected=ref['total']
        assert same==expected['latest_clone_signatures'] and unique==expected['latest_unique_watch_parent']
        observations.append(dict(step=step,newborn_matching_older=same,unique_matches_to_selection=unique))
        if step==4000:del a
    assert old['official']['positive_groups']==0
    for item in matched:
        for key in ('parent','new'):
            p=np.flatnonzero(a['uid']==item[key])
            item[key+'_alive5k']=bool(len(p))
            if len(p):assert a['root'][p[0]]==item['source']
    positive=[item['new'] for item in matched if item['new_alive5k']]
    arrays={k:np.take(a[k],np.where(np.isin(a['uid'],positive))[0],axis=0) for k in ('root','x','s','q','op','uid','birth')}
    pixel=heldout(arrays)
    z=read(HERE/'results/Z05.json')
    record=dict(script=sha(__file__),ledger_sha=sha(path),original_mask=MET['mask_sha'],samples=observations,
        matches=matched,isolated_matched_newborns_5k=pixel['family'],matched_newborns_vehicle_pixels=pixel['family_actor'],
        dominant_residual_source=z['top'][0],chosen_at2k=bool(z['top'][0]['uid0'] in families),
        recommendation='Do not prioritize another clone-only run for this fixed mask. Two post-prefix snapshot events are auditable. At least one would trigger, but the entire five selected families receive zero co-visible near-field weight at Z05 and none of their isolated broad rays exceeds 10 percent. Other snapshot times cannot be inferred from these parent matches. This is a diagnostic, not a causal estimate of retraining.')
    dest=HERE/'z1_lineage_checks.json'
    with dest.open('x') as f:json.dump(record,f,indent=1,allow_nan=False);f.write('\n')
    print(record,sha(dest))
if __name__=='__main__':check()
