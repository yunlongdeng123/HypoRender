"""Compare depth residuals in output space, without backpropagating a held camera."""
from pixel import *
def metrics(x):
    z,model,t=x
    tol=.25+.01*t
    # Negative smooth-L1 gradient w.r.t. the scalar metric depth, common global weight omitted.
    proposal=np.clip((t-model)/tol,-1.,1.)/tol
    vi=(abs(model-z)>s.tol(z))
    helpful=(z-model)*proposal>0
    original=np.abs(model-z)
    proposed=np.abs(t-z)
    return dict(n=len(z),miss=count(vi),miss_correct_sign=count(vi&helpful),
        within=count(~vi),risk=count(~vi&(proposed>s.tol(z))),recoverable=count(vi&(proposed<=s.tol(z))),
        original_mae=m.summary(original),target_mae=m.summary(proposed),
        mae_descent=float((np.sign(z-model)*proposal).mean()),
        oracle_descent=float(abs(proposal).mean()),midpoint_mae=m.summary(abs(.5*(model+t)-z)))
def run_dir():
    prep,logs,_=inputs(False)
    rec=m.read(HERE/'records/replicate.json')
    assert m.sha(HERE/'pixel.py')==rec['algorithm']
    f=m.H/'world_support.npz'
    assert m.sha(f)==rec['cloud']
    with np.load(f,allow_pickle=False) as d:cloud,frames=d['xyz'],d['raws']
    assert all(frames%5!=4)
    V=next(p for p in s.PINS if p.name=='views.json')
    assert m.sha(V)==s.PINS[V]
    v={(d['raw'],d['camera']):d for d in m.read(V)}
    output=dict(source=m.sha(Path(__file__)),cloud=rec['cloud'],previous_sha=m.sha(HERE/'records/replicate.json'),
        baseline=m.PIN,held_only=True,outputs_only=True,model_updates=0,rows=[])
    for label,raws in [('four',m.FOUR),('late',m.LATE)]:
        assembled=[]
        for i in raws:
            view=v[i,m.CAM[3]]
            _,t=targets(cloud,frames,i,view,0.)
            a=m.load(i,3,prep,logs[:1])
            x,y,z,o,beam=a['rays'].T
            x=x.astype(int);y=y.astype(int)
            use=a['added'][y,x]&(o==0)&(a['static_alpha'][y,x]>=.1)&(t[y,x]>0)
            q=np.stack([z,a['static_z'][y,x],t[y,x]])[:,use]
            row=metrics(q)
            output['rows'].append(dict(raw=i,**row))
            assembled.append(q)
            print(i,row['n'],row['miss'],row['miss_correct_sign'],row['risk'],row['recoverable'],
               *[round(row[k]['mean'],4) for k in ['original_mae','midpoint_mae','target_mae']],round(row['mae_descent'],4))
        output[label]=metrics(np.concatenate(assembled,axis=-1))
    m.save(HERE/'records/direction.json',output)
    for k in ('four','late'):print(k,output[k])
if __name__=='__main__':run_dir()
