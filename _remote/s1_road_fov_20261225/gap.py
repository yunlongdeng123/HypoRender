"""Decompose FOV minus OmniRe RGB MSE on the original five queries by a common selector."""
from policy import *
old=A.parent/'s1_side_audit_20261225'
report=read(old/'records/five.json')
panel=read(old/'records/panel.json')
refs={(x['raw'],x['view']):x for x in panel['rows']}
views={(v['raw'],v['camera']):v for v in read(Path(cfg['front3_views']))}
def psnr(x):return float(-10*np.log10(x/255**2))
def compute(full):
    rows=[]
    ref=read(W/'s1_ablate_20261223/fov/job/holdout/manifest.json')
    checkpoints=[ref]+([read(D/'road/job/holdout/manifest.json')] if full else [])
    sources=[W/'s1_ablate_20261223/fov',D/'road'][:len(checkpoints)]
    for item in report['rows']:
        i,view=item['raw'],item['view']
        c=report['source']['cameras'][view]
        v=views[i,c]
        masks=selections(v)
        s=np.load(v['semantic'],allow_pickle=False)
        a={k:masks[k] for k in ('outside','unknown','unmodeled','box_road','box_other','empty_vehicle','empty_other','actor')}
        for name,ids in [('road',[0]),('sidewalk',[1]),('built',[2,3,4]),('objects',[5,6,7]),('vegetation',[8]),('terrain',[9]),('sky',[10])]:
            a[name]=masks['background']&np.isin(s,ids)
        z={k:zone(x) for k,x in a.items()}
        assert np.all(sum(z.values())==1)
        z.update({k:zone(masks[k]) for k in ('removed','known_removed','dec9','background')})
        z.update(all_sky=zone(s==10),all_vegetation=zone(s==8),all_vehicle=zone(np.isin(s,range(13,19))))
        imgs=dict(gt=Path(v['image']),omni=W/old.name/'omni5'/f'{i:03d}_{view}.png')
        for name,src,r in zip(('fov','road'),sources,checkpoints):
            path=src/'job/holdout/pred'/f'{i:03d}_{c}.png'
            assert sha(path)==next(x['output']['sha256'] for x in r['views'] if (x['raw'],x['camera'])==(i,c))
            imgs[name]=path
        rgb={}
        for k,path in imgs.items():
            x=np.array(Image.open(path).convert('RGB'))
            if k in ('gt','omni'):assert hashlib.sha256(x.tobytes()).hexdigest()==item['sha256'][k]
            rgb[k]=canvas(x).astype('d')
        real=rgb.pop('gt')
        maps={k:((img-real)**2).mean(2) for k,img in rgb.items()}
        err={k:float(d.mean()) for k,d in maps.items()}
        for name in ('omni','fov'):
            assert abs(psnr(err[name])-refs[i,view]['scores'][name]['psnr'])<1.e-6
        series={}
        for name in list(maps)[1:]:
            b,o=maps[name],maps['omni']
            series[name]=dict(psnr=psnr(err[name]),gap_db=psnr(err[name])-psnr(err['omni']),gap=err[name]-err['omni'])
            non=~z['all_sky']
            series[name].update(non_sky_gap_db=psnr(b[non].mean())-psnr(o[non].mean()),non_sky=psnr(b[non].mean()),non_sky_omni=psnr(o[non].mean()))
            for k,mask in z.items():
                part=float((b*mask).mean())
                gap=float(((b-o)*mask).mean())
                series[name][k]=dict(area=float(mask.mean()),mse=part,gap=gap,
                                 oracle=psnr(err[name]-part)-psnr(err[name]) if part<err[name] else None,
                                 replace=psnr(err[name]-gap)-psnr(err[name]))
            assert abs(sum(series[name][k]['gap'] for k in a)-series[name]['gap'])<1.e-8
        rows.append(dict(view=view,raw=i,data=series))
    groups={}
    for view in ('front','left','right'):
        q=[s for s in rows if s['view']==view]
        assert len(q)==5
        for name in rows[0]['data']:
            def avg(u):return float(np.mean([u(x['data'][name]) for x in q]))
            d={k:avg(lambda x:x[k]) for k in ('psnr','gap','gap_db','non_sky','non_sky_omni','non_sky_gap_db')}
            for k in z:
                d[k]={f:avg(lambda x:x[k][f]) for f in ('area','mse','gap','replace')}
                if k in ('removed','known_removed','box_road','background'):
                    d[k]['oracle']=avg(lambda x:x[k]['oracle'])
            groups[view+'_'+name]=d
            print(view,name,'PSNR gap, MSE gap, perfect mask gain',np.round([d['gap_db'],d['gap'],d['removed']['oracle']],3),
                {k:round(d[k]['gap'],2) for k in [*a,'removed','background']})
    save(A/'records'/('gap_all.json' if full else 'gap.json'),dict(rows=rows,groups=groups,partition=list(a),
        source=sha(Path(__file__)),selector=sha(A/'policy.py'),source_five=sha(old/'records/five.json'),
        note='Mean per-image PSNR. gap is MSE contribution of method minus OmniRe on same fixed 832x480 grid. oracle = dB gain from setting errors to zero in this region alone. replace = gain by substituting OmniRe errors in region. No modification of inputs, no effect elsewhere. Front selector is hypothetical.'))
if __name__=='__main__':compute('--full' in sys.argv)
