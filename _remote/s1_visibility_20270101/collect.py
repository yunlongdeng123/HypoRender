"""Bundle only lightweight evidence for review. Everything dense stays on the experiment volume."""
from pathlib import Path
import sys,os
H=Path(__file__).resolve().parent
sys.path[:0]=[str(H),str(H.parent/'s1_health20_20270101')]
import movies as m
from prepare import X,N,read,load,sha,blob,space,CAMS,np
from trial import run
from gates import assess,METRICS
import gates

def cases():
    rec,scene,src,_,_=m.context()
    specs=[(172,1,'a1'),(58,2,'a17')]
    out=[]
    for i,k,name in specs:
        key=i,CAMS[k]; f=f'{i:03}_{k}.npz'
        ids,lab,core,ext,dist,valid=m.neighbors(scene,key)
        a=load(m.D/'layers'/f,rec['files'][f]['sha'])
        pic=m.sc.cv.frame(scene,src,key);gt=pic['real'];pred=pic['F20']
        with np.load(m.D.parent/'edges20'/('edge_'+f)) as edge:x0,y0,width,h=edge['rect']
        yy,xx=np.indices(ext.shape)
        region=(xx>=x0)&(xx<x0+width)&(yy>=y0)&(yy<y0+(120 if k==1 else h))
        region&=(dist<=6)&m.sc.bg.error(gt,pred)[2]&ext&(a['prob'][1]>=.5)
        y,x=np.nonzero(region);y=y//2;x=x//2
        assert len(x)==(196 if k==1 else 209)
        row,=[r for r in read(X/'fixed.json')['actors'][name]['views'] if r['file']==f]
        assert not row['fit']
        view=load(X/name/f,row['sha'])
        vals={}
        for arm in ['control','limited','thin']:
            loc=X/'verified'/('thin' if arm=='thin' else 'limited')/name
            doc=read(loc/'report.json');fn=loc/(arm+'.npy')
            assert sha(fn)==doc['arms'][arm]['sha']
            o=run(view['proj'],np.load(fn),view['depth'])[0][y,x]
            vals[arm]=dict(mean=float(o.mean()),majority=int((o>=.5).sum()))
        out.append(dict(i=i,k=k,name=name,n=len(x),unique=len(np.unique(y*480+x)),values=vals))
    return out

def main():
    space()
    cpu=read(X/'cpu_check.json')
    coverage=read(X/'coverage_final.json')
    for k,f in cpu['code'].items():assert sha(H/k)==f
    assert coverage['witness']==cpu['manifest'] and coverage['source']==sha(H/'validate.py')
    table={};actors={};times={};pins={}
    for key in ['paired','guarded','limited','thin']:
        q=read(X/'verified'/key/'results.json')
        old=read(X/key/'results.json')
        assert all(q[k]==old[k] for k in ('fixed','witnesses','actors','screens'))
        pins[key]=sha(X/'verified'/key/'results.json')
        times[key]=[old['seconds'],q['seconds']]
        assert q['fixed']==sha(X/'fixed.json')
        assert all(sha(H/f)==h for f,h in q['code'].items())
        for row in q['actors']:
            a=actors.setdefault(row['actor'],dict(views=row['check'],train=row['train'],seeds=row['seeds'],counts=row['counts'],scores={}))
            assert a['views']==row['check'] and a['counts']==row['counts']
            for arm,v in row['arms'].items():
                assert a['scores'].setdefault(arm,v['metrics'])==v['metrics']
        table.update(q['screens'])
    counts=read(X/'fixed.json')['actors']
    for name,a in actors.items():
        assert len(a['views'])+a['train']==len(counts[name]['views'])
    additional={}
    for k in ['ray_full','ray_outside9','band','far','majority']:
        v=[]
        for name,a in actors.items():
            v.append(dict(actor=name,baseline={k:a['scores']['control'][k]},candidate={k:a['scores']['limited'][k]}))
        # These are all lower-is-better occupancy rates.
        for row in v:
            for side in ('baseline','candidate'):row[side]={'ray':row[side][k]}
        additional[k]=gates._summary(v,'ray')
    assert len(actors)==14 and sum(len(a['views']) for a in actors.values())==90
    ck=read(N/'review20/F20.json')
    assert ck['checkpoint']==coverage['checkpoint']==cpu['frozen']
    assert (N/'scale25/PAUSE_AFTER_STAGE').is_file()
    output=dict(cpu=cpu,coverage=coverage,actors=actors,screens=table,more=additional,cases=cases(),
                seed_contract=q['fixed'],code=dict(q['code'],**{'collect.py':sha(H/'collect.py')}),
                replay_identical=True,duration=times,receipts=pins)
    blob(H/'evidence.json',output)
    print(output['cases'])
    print(additional['ray_outside9'])
if __name__=='__main__':main()
