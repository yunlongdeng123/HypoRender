"""Paired masked LPIPS and PSNR on the unchanged full-resolution crop grid."""
from pathlib import Path
import sys,time,os,json
H=Path(__file__).resolve().parent
BASE=H.parent/'s1_mechanism_20261231'
sys.path[:0]=[str(H),str(BASE)]
from score_probes import space,maps,e,ROOT,cores,np,view,K
from build_runtime import save
OUT=ROOT/'probe_v2'
def evaluate(path,keys,ctx,net,ph):
    print('scoring',path.name,flush=True)
    v=e.read(path)
    group,tag,kind=v['group'],v['actor'],v['kind']
    assert path==OUT/f'{kind}_{group}_{tag}.json'
    assert v['keys']==K and v['checkpoint']==e.read(ROOT/'STOP_AT_10000.json')['checkpoint']
    for f,digest in v['source'].items():assert e.sha(H.parent/f)==digest,f
    assert [r['raw'] for r in v['rows']]==sorted(r['raw'] for r in keys if (r['actor'],r['group'])==(tag,group))
    prev=e.read(BASE/f'{"physical" if kind=="ramp" else "temporal"}_{group}_{tag}.json')
    checks={'p6_0':'split_0','p2_0':'small_0'} if kind=='ramp' else {'inter_dc':'inter_dc','block_dc':'block_dc'}
    rows=[]
    for r,old in zip(v['rows'],prev['rows']):
        raw=r['raw']
        assert raw==old['raw']
        gt,pred,body,core,valid,prior=view(ctx,tag,raw)
        original=pred('G10')
        f=OUT/r['file']
        assert f.parent==OUT and e.sha(f)==r['hash']
        x=np.load(f,allow_pickle=False)
        assert x.shape==(len(v['order']),body.sum(),3)
        for im in gt,original:im[~body]=128
        rec=dict(raw=raw,actor=tag,pixels=int(body.sum()),omni=prior[2],lp={},psnr={})
        for k,rgb in zip(['native']+v['order'],[original[body],*x]):
            im=original.copy();im[body]=rgb
            rec['lp'][k]=float(ph.lp(net,[gt,im],valid)[0])
            rec['psnr'][k]=float(-10*np.log10(np.mean(((rgb.astype('d')-gt[body])/255)**2)))
        err=abs(rec['lp']['native']-prior[0])
        for a,b in checks.items():
            for m in ('lp','psnr'):err=max(err,abs(rec[m][a]-old[m][prev['order'].index(b)]))
        assert err<2e-6,err
        rows.append(dict(**rec,error=err))
    assert len(rows)==len(v['rows'])
    print(tag,group,{k:round(float(np.mean([r['lp'][k] for r in rows])),6) for k in rows[0]['lp']},flush=True)
    doc=dict(v,scorer=e.sha(Path(__file__)),reader=e.sha(BASE/'score_probes.py'),input=e.sha(path),rows=rows)
    raw=(json.dumps(doc,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    dest=H/('result_'+path.name)
    if dest.exists():assert dest.read_bytes()==raw
    else:
        tmp=dest.with_suffix('.tmp')
        tmp.write_bytes(raw);tmp.replace(dest)
def main():
    space()
    keys=[r for r in e.read(ROOT/'cohort/keys.json') if r['group'].startswith('left_')]
    assert len(keys)==150 and e.sha(ROOT/'cohort/keys.json')==K
    ctx=maps.data()
    sys.path.insert(0,str(e.H/'init_eval'))
    import photo as ph
    assert ph.vis.WEIGHTS==ctx[-1]['weights']
    net=ph.vis.network()
    os.sched_setaffinity(0,{cores[-1]})
    files={OUT/(k+'_'+r['group']+'_'+r['actor']+'.json') for r in keys for k in ['ramp','refit'] if k=='refit' or r['group']=='left_only'}
    assert len(files)==13
    end=time.monotonic()+2100
    with ph.torch.no_grad():
        while files:
            for f in sorted(p for p in files if p.exists() and time.time()-p.stat().st_mtime>1):
                if '--resume' not in sys.argv or not (H/('result_'+f.name)).exists():evaluate(f,keys,ctx,net,ph)
                files.remove(f)
            if files:
                assert '--follow' in sys.argv and time.monotonic()<end
                time.sleep(4)
    assert not ph.torch.cuda.is_initialized()
    print('all 13 complete')
if __name__=='__main__':main()
