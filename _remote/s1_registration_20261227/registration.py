"""Reproduce ZNCC outcomes and perturb only one observation at a time."""
from readout import m,sc,canvas,sha,read,save,A,G,W,SCALE,Path,sys,np,cv2,io
import alignment as a
B=Path(__file__).resolve().parent
O=W/B.name
idx=read(O/'ref/index.json')
files=read(G/'rgb/manifest.json')
proof={(r['raw'],r['camera']):r['hashes'] for r in read(A/'records/hires_color.json')['views']}
pred={l:read(G/'hires'/l/'manifest.json')['files'] for l in ('D15','H15')}
arch=W/'s1_median_seam_20261226'/'score_omni40'
legacy=[SCALE/'15k/score_color',G/'15k/score_color',arch]
def rd(path,pin):
    assert sha(path)==pin
    return cv2.imread(str(path))
from functools import lru_cache
@lru_cache(maxsize=4)
def views(i,c,omni):
    stem=f'{i:03}_{c}';key=stem+'.png'
    f='holdout/physical/'+stem+'.u8'
    assert sha(G/'rgb'/f)==files[f]
    ims={'real':canvas(np.fromfile(G/'rgb'/f,dtype='B').reshape(640,960,3)[:,:,::-1].copy())}
    for l in ('D15','H15'):
        folder=G/'hires'/l
        ims[l]=canvas(rd(folder/'corrected'/key,proof[i,c][l]))
        ims[l+'Raw']=canvas(rd(folder/'pred'/key,pred[l][stem+'.npz']['prediction']))
    if omni:
        mm=next(r for r in read(O/'omni/complete.json')['rows'] if (r['raw'],r['camera'])==(i,c))
        ims['Omni']=canvas(rd(O/'omni/renders'/key,mm['sha256']))
    for l,folder in zip(['D480','H480','O480'],legacy):
        row=next(r for r in read(folder/'inputs.json')['rows'] if (r['raw'],r['camera'])==(i,c))
        ims[l]=rd(folder/'canvas'/key,row['images']['trial']['sha256'])
    return ims
def info(z):
    why=[s for s,ok in [('edge',z['edge']),('peak',z['peak']<.55),('margin',z['margin']<.015),('texture',z['texture']<5)] if ok]
    assert bool(why)==(not z['ok'])
    return dict(z,why=why)
def detail(u,v):
    f,r=info(a.peak(u,v)),info(a.peak(v,u))
    return dict(f=f,r=r,ok=f['ok'] and r['ok'],px=float(.5*(np.linalg.norm(f['xy'])+np.linalg.norm(r['xy']))))
def scan(row,omni):
    i,k=row['raw'],row['side']
    u,v=[np.load(O/'ref'/f"{row['name']}_{j}.npz") for j in (1,k)]
    mask=u['valid']
    np.testing.assert_array_equal(mask,v['valid'])
    x,y=u['canvas'][mask],v['canvas'][mask]
    record=dict(row,box=[np.r_[z.min(0),z.max(0)].tolist() for z in [x,y]] if len(x) else None)
    if len(x)<30:return record
    front,side=[views(i,m.CAM[j],omni) for j in (1,k)]
    assert sha(m.V/'alignment.py')==sc.PINS[m.V/'alignment.py']
    restored=m.shifts({1:list(front.values()),k:list(side.values())},k,np.c_[x,y],np.ones(len(x),bool))
    f={l:a.patches(a.gray(im),x) for l,im in front.items()}
    s={l:a.patches(a.gray(im),y) for l,im in side.items()}
    z={}
    for l,old in zip(front,restored['estimates']):
        r=detail(f[l],s[l])
        assert r['ok']==old['ok'] and abs(r['px']-old['px'])<1e-7
        if l in ('real','D15','H15'):
            goal=row['px'][['real','D15','H15'].index(l)]
            assert r['ok']==(goal is not None) and (goal is None or abs(r['px']-goal)<1e-7)
        z[l]=r
        if l in ('D15','H15','Omni'):
            r['front']=detail(f['real'],f[l])
            r['side']=detail(s['real'],s[l])
            r['real_front']=detail(f['real'],s[l])
            r['real_side']=detail(f[l],s['real'])
            r['zero_sd']=[float(obs[len(obs)//2].std()) for obs in (f[l],s[l])]
            r['same_mae']=[float(abs(t[l][144]-t['real'][144]).mean()) for t in [f,s]]
    z['swap_F']=detail(f['D15'],s['H15'])
    z['swap_S']=detail(f['H15'],s['D15'])
    return dict(record,metrics=z)
def run(omni):
    rows=[scan(row,omni) for row in idx['rows']]
    eligible=[r for r in rows if 'metrics' in r]
    assert len(eligible)==48
    for l in eligible[0]['metrics']:
        print(l,sum(r['metrics'][l]['ok'] for r in eligible))
    for q in eligible:
        r=q['metrics'];h=r['H15']
        if h['ok'] and r['D15']['ok']:continue
        print(q['name'],q['usable'],''.join('+' if r[l]['ok'] else '-' for l in ('real','D15','H15',('Omni' if omni else 'O480'),'H15Raw','H480','swap_F','swap_S','real' )),*[str(h[k]['why'])+' '+str(np.round(h[k]['xy']+[h[k]['peak'],h[k]['margin'],h[k]['texture']],3)) for k in ('f','r')],np.round(h['same_mae'],2))
    save((B/'records/registration.json') if omni else (O/'pre.json'),dict(source=sha(__file__),alignment=sha(m.V/'alignment.py'),input=sha(O/'ref/index.json'),rows=rows))
if __name__=='__main__':run('final' in sys.argv)
