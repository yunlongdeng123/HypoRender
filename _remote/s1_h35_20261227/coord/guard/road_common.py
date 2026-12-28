"""Matched denominator for all arms. Only sparse CPU replays on the original road beam list."""
from road_sparse import *
def main():
    parts=inputs()
    evidence=read(HERE/'road_uid.json')
    assert evidence['prior']==sha(HERE/'road_sparse.json')
    ids=evidence['contributors']['1']
    assert len(ids)==10 and ids==evidence['contributors']['3']
    children=[s['child'] for s in evidence['matched_pairs']]
    a,v,_,s=setup('Z05')
    names=('D05','Z05','Z05_drop_5_clones','Z05_drop_10')
    records={}
    for (i,j),part in parts.items():
        al=[*part['a'].T];er=[*part['dz'].T]
        if i==69:
            for block in [children,ids]:
                trimmed=dict(a,op=a['op'].copy());trimmed['op'][np.isin(a['uid'],block)]=0
                x,y=evaluate(trimmed,camera('Z05',trimmed,v,i,j),part,s['uid0'])[0]['all']
                al.append(x);er.append(y)
        else:
            assert read(HERE/'road_sparse.json')['source']['Z05'][f'{i:03}_{j}']['n_contributors']==0
            al.extend([al[1]]*2);er.extend([er[1]]*2)
        records[i,j]=dict(part,a=np.stack(al,1),dz=np.stack(er,1))
    def metrics(raws):
        f,r=[d.stack([records[i,j] for i in raws]) for j in [1,3]]
        cov=(f['a']>=.5)&(r['a']>=.5);joint=cov.all(1);ok=flags(f)&flags(r)
        lost=ok[:,0]&~ok[:,1]
        diff=np.linalg.norm(f['dz'][:,:,None]*f['dirs'][:,None]-r['dz'][:,:,None]*r['dirs'][:,None],axis=2)
        out=dict(n=len(lost),all_four_covered=int(joint.sum()))
        for m,n in enumerate(names):
            known=lost&~ok[:,m]
            out[n]=dict(both_pass=int(ok[:,m].sum()),both_covered=int(cov[:,m].sum()),
                lost_uncovered=int((known&~cov[:,m]).sum()),lost_still_bad_when_covered=int((known&cov[:,m]).sum()),
                mae_m=[float(abs(view['dz'][joint,m]).mean()) for view in (f,r)],
                disagreement_m=float(diff[joint,m].mean()),p95_m=float(np.quantile(diff[joint,m],.95)))
        return out
    result=dict(script=sha(__file__),uids=sha(HERE/'road_uid.json'),all890=metrics(d.FOUR),by_raw={str(i):metrics([i]) for i in d.FOUR},
        notes=['Original archived D05 and Z05, and CPU Z05 replay without 5 exact new copies or without 5 parent/newborn pairs. Other three instants have zero support from this family at these pixels.',
          'Counts always use all matched beams. Errors use a single common subset covered in both cameras in all four arms. Lost refers to originally passing D05 and failing Z05.'])
    print(result['all890'])
    with (HERE/'road_common.json').open('x') as f:json.dump(result,f,indent=1,allow_nan=False);f.write('\n')
if __name__=='__main__':main()
