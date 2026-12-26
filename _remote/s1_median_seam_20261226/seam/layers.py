"""Additive attribution of the calibrated within-view seam using a native S1 5K replay.

Usage from this directory:
$P -B layers.py --self                   # synthetic additive identities, no data writes
$P -B layers.py                          # frozen layer arrays, 39 times x 3 cameras
$P -B layers.py --brief                  # compact baseline table only
"""
import seam as s
from seam import Path,np,cv2,sha,json,argparse,io,hashlib
HERE=Path(__file__).resolve().parent
ROOT=s.W/HERE.parent.name/'native/layers'
R=HERE/'baseline.json'
assert sha(HERE/'seam.py')=='1887b8ca16bdeba1a958838a095f4a65655429aa4358313715818410c8598b6e'
assert sha(R)=='f3ae83f9000fd741bd1dadeea14f1c0ca7a25231c116c75855a459261ffeb89e'
ref=json.loads(R.read_bytes())
terms=['real','render','E','P_minus_aE','clip','quantization','replay_delta','P','one_minus_a_times_E','alpha']
def brief():
    out={k:v for k,v in ref.items() if k!='rows'}
    out.update(brief_source=sha(__file__),full=sha(R))
    out['right_sky']=[{k:r[k] for k in ('raw','rows','x','boundary','signed_effect','peak_offset_px')} for r in ref['rows']['R_to_F_sky']]
    (HERE/'summary.json').write_text(json.dumps(out,separators=(',',':'),allow_nan=False)+'\n')

def values(i,k,fn,synthetic=False):
    target=cv2.imread(str(fn),-1)[:,:,::-1]
    assert target.shape==(320,480,3)
    name=f'{i:03}_{s.CAM[k]}.npz'
    if synthetic:
        env=target.astype('f')/255
        a=np.full((320,480),.25,dtype='f')
        p=env*a[...,None]
        h=None
    else:
        b=(ROOT/name).read_bytes()
        h=hashlib.sha256(b).hexdigest()
        with np.load(io.BytesIO(b),allow_pickle=False) as arrays:
            env=arrays['env'];a=arrays['alpha'];p=arrays['rgb']
    assert env.shape==p.shape==target.shape and a.shape==target.shape[:2]
    assert all(v.dtype==np.float32 and np.isfinite(v).all() for v in (env,a,p))
    assert a.min()>=-1.e-4 and a.max()<1.0001
    replay=np.rint(np.clip(p+(np.float32(1.)-a[...,None])*env,0,1)*255).astype('B')
    delta=abs(replay.astype(int)-target)
    metric=dict(raw=i,camera=s.CAM[k],sha=h,max=int(delta.max()),sum=int(delta.sum()),changed_pixels=int(np.any(delta,2).sum()))
    # Separate clip, quantization and any floating-point differences from native RGB re-export.
    E=255.*env.astype('d');P=255.*p.astype('d');A=a.astype('d')
    corr=P-A[...,None]*E
    X=E+corr;clip=np.clip(X,0,255)
    def l(q):return q@np.asarray([.2126,.7152,.0722])
    arrays=[l(target),l(E),l(corr),l(clip-X),l(replay-clip),l(target.astype('d')-replay),l(P),l((1-A[...,None])*E),A]
    assert np.max(abs(arrays[0]-sum(arrays[1:6])))<1.e-8
    assert np.max(abs(arrays[0]-arrays[6]-arrays[7]-sum(arrays[3:6])))<1.e-8
    return arrays,metric
def decomp(vals):
    # Each statistic here is linear, including control subtraction. Do not apportion the nonlinear MAE.
    real,render,E,corr,clip,quant,replay,P,Q,a=vals
    assert abs(render-(E+corr+clip+quant+replay))<1.e-7
    assert abs((P+Q)-(E+corr))<1.e-7
    return dict(zip(terms,vals),E_relative_to_real=E-real,render_relative_to_real=render-real)
def compact(rows,field):
    return decomp(np.mean([r[field] for r in rows],axis=0).tolist())
def group(rows):
    out=dict(n=len(rows),rows=sum(r['rows'] for r in rows))
    for f in ('boundary','excess','control_shared','control_exclusive'):
        out[f]=compact(rows,f)
    # Bootstrap bundles entire shots, retaining jointly measured real and render values.
    g=np.asarray([r['excess'] for r in rows])
    mat=np.stack([g[:,1]-g[:,0],g[:,2]-g[:,0],g[:,3],g[:,4:7].sum(1)],axis=1)
    raw=np.asarray([r['raw'] for r in rows])
    blocks=np.unique(raw//20)
    draws=np.random.default_rng(651).choice(blocks,(3000,len(blocks)),replace=True)
    weights=(draws[:,:,None]==(raw//20)[None,None,:]).sum(1)
    bs=weights@mat/weights.sum(1)[:,None]
    ci=np.percentile(bs,[2.5,97.5],axis=0)
    out.update(components=['render - real','E - real','P - alpha*E','clip + quantization + replay'],
        mean=mat.mean(0).tolist(),ci95=ci.T.tolist(),positive=(mat>0).sum(0).tolist(),
        env_dominates=int((abs(mat[:,1])>abs(mat[:,2])).sum()),
        env_same_direction=int((np.sign(mat[:,1])==np.sign(mat[:,0])).sum()),
        corr_same_direction=int((np.sign(mat[:,2])==np.sign(mat[:,0])).sum()))
    return out

def run(synthetic):
    sources,hold=s.holdout(s.BASE,True)
    assert hold==ref['source_holdouts'][0]
    groups={k:[] for k in ref['rows']}
    checks=[];pair_rows=[]
    for i in s.HELD:
        data={k:s.source(s.V[i,k]) for k in s.CAM}
        layers={}
        for k,c in s.CAM.items():
            layers[k],check=values(i,k,sources[i,c],synthetic)
            checks.append(check)
        for k,j,name in [(3,1,'R_to_F'),(1,3,'F_to_R'),(2,1,'L_to_F'),(1,2,'F_to_L')]:
            for kind in ('sky','road'):
                key=name+'_'+kind
                row=s.strips(i,k,j,data,kind,layers[k])
                if not row:continue
                recorded=next(r for r in ref['rows'][key] if r['raw']==i)
                assert row['rows']==recorded['rows']
                for f in ('boundary','excess','control_shared','control_exclusive'):
                    np.testing.assert_allclose(row[f][:2],recorded[f],rtol=0,atol=1.e-8)
                    decomp(row[f])
                groups[key].append(row)
        pair=s.sky_pairs(i,data,[{k:layers[k][n] for k in s.CAM} for n in range(len(terms)-1)])
        old=next(r for r in ref['pair_rows'] if r['raw']==i)
        assert old['n']==pair['n']
        np.testing.assert_allclose(pair['signed'][:2],old['signed'],rtol=0,atol=1.e-8)
        decomp(pair['signed'])
        pair_rows.append(pair)
    stats={k:group(rows) for k,rows in groups.items()}
    for k,v in stats.items():
        orig=ref['stats'][k]
        assert v['n']==orig['n']
        assert abs(v['mean'][0]-orig['signed_effect'][1])<1.e-8
        if synthetic:
            assert abs(v['mean'][2])<1.e-8
            assert abs(v['mean'][1]-v['mean'][0])<1.e-5
    x=np.array([q['max'] for q in checks])
    summary=dict(views=len(checks),max_abs=int(x.max()),changed=sum(q['changed_pixels'] for q in checks),
        total=320*480*len(checks),mae=sum(q['sum'] for q in checks)/(320*480*3*len(checks)),identical=int((x==0).sum()))
    print('Identity check',summary,flush=True)
    assert len(checks)==117 and summary['max_abs']<=1 and summary['mae']<1.e-4
    output=dict(method='Synthetic exact composition test' if synthetic else 'Frozen 5K holdout replay',source=sha(__file__),
        baseline_sha=sha(R),metrics_sha=sha(HERE/'seam.py'),checkpoint=s.PIN,
        sources=str(ROOT),replay=summary,checks=checks,
        notes=dict(method='Mean signed contrasts in 8-bit luma. alpha is a separate unitless contrast. Exact same rows as baseline.',
          boundary='Exclusive minus shared. excess = boundary minus mean of the two controls. render minus real on excess equals signed_effect.',
          layers='E = environment only. P = raw premultiplied Gaussian RGB. Y = E + (P - alpha E) = P + (1-alpha)E, then clip + quantization + replay_delta.',
          attribution='Signed contrasts add exactly. Environment relative to real plus Gaussian correction plus rounding equals full contrast relative to real. Opposite signs cancel.',
          confidence='20-raw time blocks, 3000 paired draws. Attribution describes existing layers, not causal effects after retraining.',
          sky_pair='Matched directions at infinity. Only signed gap is additive. Right minus front.'),
        stats=stats,per_time={key:[dict(raw=v['raw'],rows=v['rows'],boundary=v['boundary'],excess=v['excess']) for v in groups[key]]
            for key in ('R_to_F_sky','F_to_R_sky','R_to_F_road')},terms=terms,
        sky_pair_signed=compact(pair_rows,'signed'))
    for key in ('R_to_F_sky','F_to_R_sky','R_to_F_road','L_to_F_sky'):
        print(key,stats[key]['mean'],stats[key]['ci95'],stats[key]['env_dominates'],flush=True)
    print('sky_pair',output['sky_pair_signed'],flush=True)
    if not synthetic:
        out=HERE/'layers.json'
        out.write_text(json.dumps(output,separators=(',',':'),allow_nan=False)+'\n')
        print(out.stat().st_size,sha(out),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    group_cli=p.add_mutually_exclusive_group()
    group_cli.add_argument('--self',action='store_true')
    group_cli.add_argument('--brief',action='store_true')
    args=p.parse_args()
    if args.brief:brief()
    else:run(args.self)
