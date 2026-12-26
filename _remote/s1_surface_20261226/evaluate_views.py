"""All methods compared on identical beams, including low registration coverage."""
from pathlib import Path
import sys
M=Path(__file__).resolve().parent.parent/'s1_median_seam_20261226'
import score
sys.path.insert(0,str(M))
import score_pair as pair
import score as s
from score_pair import Path,W,read,save,sha,np
A=Path(__file__).resolve().parent;D=W/A.name
V=W/M.name
def run(names='ABCDE',write=True):
    dirs=[];labels=[];appearance={}
    for n in names:
        raw={'A':pair.BASE,'B':V/'road/score_pred'}.get(n,D/n/'score_pred')
        color=V/'score_supported' if n=='A' else D/n/'score_color'
        app=D/'appearance/A' if n=='A' else D/n/'appearance'
        q=read(app/'metrics.json')
        assert q['predictions_sha']==sha(app/'predictions.json')
        assert q['hashes']['source']==sha(A/'appearance/post.py')
        assert q['checkpoint']==read(raw.parent/'job/complete.json')['sha256']
        assert len(q['frames'])==39
        appearance[n]={k:q[k] for k in ('checkpoint','seam','sky','psnr','hashes','predictions_sha')}
        labels.extend([n,n+'+'])
        dirs.extend([raw,color])
    labels.append('Omni40');dirs.append(V/'score_omni40')
    loaded=[pair.load(path) for path in dirs]
    assert sha(dirs[0]/'summary.json')==pair.PIN
    for sample in loaded:
        assert sample[1]==loaded[0][1] and sample[0]['frozen']==loaded[0][0]['frozen']
        for x,y in zip(loaded[0][2],sample[2]):
            assert all(x['images'][k]==y['images'][k] for k in ('real','legacy'))
    allrows=[r[-1] for r in loaded]
    groups={}
    for units in zip(*allrows):
        r=units[0]
        assert all(all(x[k]==r[k] for k in ('raw','pair','actor','n')) for x in units)
        for k in ('residual','mae'):
            assert all(x[k][:2]==r[k][:2] for x in units)
        row={k:r[k] for k in ('raw','pair','actor','n')}
        for k in ('residual','mae','px'):
            if r[k] is None:assert all(x[k] is None for x in units);row[k]=None
            else:row[k]=[r[k][0]]+[x[k][-1] for x in units]
        actor=r['actor'];grp='static' if actor=='static' else 'vehicle'
        for key in {grp,grp+'_'+r['pair'],actor}|({'without_a19'} if actor!='a19' and grp=='vehicle' else set()):
            groups.setdefault(key,[]).append(row)
    out={}
    for tag,rows in sorted(groups.items()):
        q={k:np.array([r[k] for r in rows]).mean(0).tolist() for k in ('mae','residual')}
        tests=[r['px'] for r in rows if r['px'] is not None];ok=[a for a in tests if all(x is not None for x in a)]
        out[tag]=dict(samples=len(rows),points=sum(r['n'] for r in rows),**q,eligible=len(tests),common=len(ok),
            success=[sum(x[i] is not None for x in tests) for i in range(len(labels)+1)],
            px=np.mean(ok,0).tolist() if ok else None,p95=np.percentile(ok,95,axis=0).tolist() if ok else None)
    v=out['vehicle']
    assert v['samples']==54 and v['eligible']==48 and v['success'][:3]==[46,17,17]
    visual={cam:{key:[a[0]['visual'][cam][key]['mean'][-1] for a in loaded] for key in pair.METRICS} for cam in ['all',*s.m.CAM.values()]}
    pairs=[('A','A+'),('A','Omni40'),('A+','Omni40')]
    for k in names[1:]:
        pairs.extend([(k,k+'+'),('A',k),('A+',k+'+')])
    if 'E' in names:pairs.extend([('B','C'),('B','D'),('D','E'),('D+','E+')])
    vs=['real']+labels
    differences={}
    for a,b in pairs:
        i,j=map(vs.index,[a,b])
        qa=loaded[i-1][3];qb=loaded[j-1][3]
        key=a+' to '+b
        block=differences[key]=dict(visual={},groups={})
        for what in pair.METRICS:
            block['visual'][what]=s.difference(qa,np.array([[x[what][-1],y[what][-1]] for x,y in zip(qa,qb)]))
        for tag in ('vehicle','static','vehicle_FR','vehicle_LF','without_a19','a3'):
            units=groups.get(tag)
            if not units:continue
            q=block['groups'][tag]={}
            for metric in ['residual','mae','px']:
                raw=[r for r in units if r[metric] is not None and (metric!='px' or all(r[metric][t] is not None for t in (0,i,j)))]
                if not raw:continue
                v=np.array([[r[metric][t] for t in (i,j)] for r in raw])
                q[metric]=dict(s.difference(raw,v),p95=np.percentile(v,95,axis=0).tolist())
    result=dict(labels=vs,visual_labels=labels,groups=out,differences=differences,visual=visual,appearance=appearance,
        source=sha(Path(__file__)),scores=[dict(dir=str(d),sha256=sha(d/'summary.json')) for d in dirs],
        actor_equal={k:a[0]['actor_equal'] for k,a in zip(labels,loaded)},protocol=loaded[0][0]['protocol'],intersection='Includes real, OmniRe and every raw and corrected image for all-method registration. Each pair uses real plus that pair.',
        fit='39 held-out times for S1. OmniRe-noSMPL 40K trained on all 199 times. Plus sign is an appearance fit on 160 training times only.')
    if write:save(A/'records/visual.json',result)
    print(labels,visual['all']['psnr'],out['vehicle'])
if __name__=='__main__':
    if len(sys.argv)>1:run(sys.argv[1],False)
    else:run()

