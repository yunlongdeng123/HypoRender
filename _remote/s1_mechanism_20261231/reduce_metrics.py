"""Reduce compact, keyed CPU probe results. No model files needed."""
import hashlib,sys,json,math
from pathlib import Path
import numpy as np
from statistics import mean
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H))
import consistency
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(name):return json.loads((H/name).read_bytes())
def stable(x):
    # Aggregate-only rounding avoids version-dependent Python float summation.
    if isinstance(x,float):return float(format(x,'.12g'))
    if isinstance(x,dict):return {k:stable(v) for k,v in x.items()}
    if isinstance(x,list):return [stable(v) for v in x]
    return x
def seal(name,v):
    b=(json.dumps(stable(v),allow_nan=False,sort_keys=True,separators=(',',':'))+'\n').encode()
    p=H/name
    if '--verify' in sys.argv:assert p.read_bytes()==b,name
    else:p.write_bytes(b)
    print(name,len(b),sha(p))
W=read('weight.json')['common14']
def metric(rows):
    return {k:{n:mean(r[k][n] for r in rows) for n in rows[0][k]} for k in ['lp','psnr']}
def closure(rows):
    return {n:sum((r['lp']['native']-r['lp'][n])/(14*W['counts'][r['actor']]) for r in rows)*100/W['gap']
            for n in rows[0]['lp']}
def compare(rows,a,b):
    x=[r['lp'][a]-r['lp'][b] for r in rows]
    blocks=sorted({r['raw']//10 for r in rows})
    leave=[mean(v for v,r in zip(x,rows) if r['raw']//10!=k) for k in blocks] if len(blocks)>1 else []
    return dict(delta=mean(x),wins=sum(v<0 for v in x),ties=x.count(0),leave10=[min(leave),max(leave)] if leave else [])
def physical(rows):
    o=metric(rows)
    lp=o['lp']
    gain=lp['split_0']-lp['clone_0']
    order=((lp['split_0']-lp['ordered_0'])+(lp['order_only']-lp['clone_0']))/2
    pairs=[('split_0','ordered_0'),('ordered_0','clone_0'),('split_anchor_16','clone_anchor_16'),
           ('split_16','clone_16'),('split_64','clone_64'),('ordered_64','clone_64'),
           ('small_64','clone_64'),('split_64','split_16'),('clone_64','clone_16')]
    effect=dict(total=gain,order=order,other=gain-order,fraction=order/gain,
                keep_order=lp['split_0']-lp['ordered_0'],
                sh=lp['split_0']-lp['split_parent_rgb'],anchor=lp['split_anchor_16']-lp['clone_anchor_16'])
    return dict(n=len(rows),**o,effect=effect,closed=closure(rows),pairs={a+'-'+b:compare(rows,a,b) for a,b in pairs})
def temporal(rows,docs):
    out=metric(rows)
    angles=consistency.aggregate([d['stats']['angles'] for d in docs])
    out.update(angles=angles,n=len(rows),transfer={})
    for mode in ['inter','block']:
        splits=[x for d in docs for x in d['stats']['splits'] if x['mode']==mode]
        tt=[y for x in splits for y in x['test']]
        assert len(tt)==len(rows)
        out['transfer'][mode]=dict(n=len(tt),covered=mean(r['covered'] for r in tt),alignment_pos=sum(r['alignment']>0 for r in tt),
            mse_win=sum(r['delta_sse']<0 for r in tt),delta_mse=sum(r['delta_sse'] for r in tt)/sum(r['channels'] for r in tt),
            overlap=mean(x['overlap'] for x in splits),min_source_gap=mean(r['nearest'] for r in tt),
            pairs={k:compare(rows,mode+'_'+a,mode+'_'+b) for k,a,b in [('cross_size','cross','large'),('cross_energy','cross','energy'),('all_dc','all','dc')]})
    out['dc_changed_channels']=sum(d['stats']['dc_disagreements'] for d in docs)
    out['closed']=closure(rows)
    return out
def alignment(rr):
    rows=[r for r in rr if r['G10']['ok'] and r['Omni40']['ok']]
    out=dict(n=len(rows),tested=len(rr))
    for k in ['G10','Omni40']:
        x=[r[k] for r in rows]
        m={q:mean(r[q] for r in x) for q in ('shift','mse0','mse1','mse_int','grad_ratio','disagreement','grad0','grad_gt')}
        out[k]=dict(**m,mse_reduction=1-m['mse1']/m['mse0'],touch=sum(r['boundary'] for r in x))
    return out
def lag(rows):
    x=np.asarray([r['lp'] for r in rows])
    assert len({(r['actor'],r['raw'],r['sign']) for r in rows})==len(rows)
    out=dict(n=len(rows),targets=len({(r['actor'],r['raw']) for r in rows}),support=mean(r['support'] for r in rows),
             lpips=dict(zip(read('lag.json')['order'],x.mean(0).tolist())),native=float(x[:,0].mean()))
    for i,k in enumerate(['self','near','far']):
        stats=[r['stats'][i] for r in rows]
        v=x[:,1+2*i]-x[:,2+2*i]
        out[k]=dict(extra=float(v.mean()),wins=int((v>0).sum()),align=sum(r['dot']>0 for r in stats),
                    mse_win=sum(2*r['dot']>r['norm'] for r in stats),mse_delta=sum(r['norm']-2*r['dot'] for r in stats)/sum(r['base'] for r in stats))
    return out
def main():
    all_files=['weight.json','lag.json','alignment.json','samples.json']
    old=read('weight.json')
    results={}
    lagrows=read('lag.json')['rows']
    assert len(lagrows)==110
    alignrows=read('alignment.json')['rows']
    for group in ['left_only','left_paired']:
        def get(kind):
            files=sorted(H.glob(f'{kind}_{group}_a*.json'))
            all_files.extend(p.name for p in files)
            docs=[read(p.name) for p in files];rows=[]
            for d in docs:
                assert d['kind']==kind and d['group']==group and d['checkpoint']==old['checkpoint']
                assert d['scorer']==sha(H/'score_probes.py') and d['source']==sha(H/'probe.py')
                assert d['order']==docs[0]['order']
                if kind=='temporal':
                    assert d['stats']['consistency']==sha(H/'consistency.py') and d['stats']['temporal']==sha(H/'temporal.py')
                    for mode in ('inter','block'):
                        test=[]
                        for x in d['stats']['splits']:
                            if x['mode']!=mode:continue
                            z=[r['raw'] for r in x['test']]
                            assert not set(z).intersection(x['train'])
                            test.extend(z)
                        assert sorted(test)==[r['raw'] for r in d['rows']]
                for r in d['rows']:
                    assert r['err']<2e-6 and len(d['order'])==len(r['psnr'])==len(r['lp'])
                    rows.append(dict(actor=d['actor'],raw=r['raw'],omni=r['omni'],
                          **{k:dict(zip(d['order'],r[k])) for k in ['lp','psnr']}))
            assert len(rows)==len({(r['actor'],r['raw']) for r in rows})==75
            return docs,rows
        docs,tr=get('temporal')
        ar=[r for r in alignrows if r['group']==group]
        assert {(r['actor'],r['raw']) for r in ar}=={(r['actor'],r['raw']) for r in tr}
        if group=='left_only':
            pd,pr=get('physical')
            for a,b in zip(pr,tr):
                assert (a['actor'],a['raw'],a['omni'],a['lp']['native'])==(b['actor'],b['raw'],b['omni'],b['lp']['native'])
            assert abs(physical(pr)['lp']['clone_16']-old['hard']['mean']['clone16'])<1e-7
            assert abs(temporal(tr,docs)['lp']['inter_dc']-old['hard']['mean']['dc16'])<1.e-5
        results[group]={}
        for tag in ['all']+[d['actor'] for d in docs]:
            subset=lambda records:[r for r in records if tag=='all' or r['actor']==tag]
            item=dict(temporal=temporal(subset(tr),subset(docs)),alignment=alignment(subset(ar)))
            if group=='left_only':item.update(physical=physical(subset(pr)),lag=lag(subset(lagrows)))
            results[group][tag]=item
    assert len(all_files)==17 and len(results['left_paired'])==6
    seal('mechanism.json',results)
    seal('evidence.json',dict(step=10000,checkpoint=old['checkpoint'],parent_commit='4c92f25a13c716cabbc339b6cd403dd3835f7c0a',
        files={name:sha(H/name) for name in all_files+['mechanism.json']+[f.name for f in sorted(H.glob('*.py'))]}))
if __name__=='__main__':main()
