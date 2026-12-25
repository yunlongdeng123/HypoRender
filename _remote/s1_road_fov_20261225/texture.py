"""ANOVA of residuals inside labelled regions. Pixel-weighted within each 832x480 image."""
from gap import *
def decompose(u,m,k):
    # Half-open k x k cells aligned to (0,0). Regions never mix across semantic labels.
    assert 480%k==832%k==0
    a=m.reshape(480//k,k,832//k,k)
    count=a.sum((1,3))
    b=(u*m[:,:,None]).reshape(480//k,k,832//k,k,3)
    sums=b.sum((1,3))
    low=float((sums**2/count.clip(min=1)[:,:,None]).sum()/u.size)
    total=float((b*b).sum()/u.size)
    assert low>=0 and total+1.e-9>=low
    return np.array([total,low,total-low])

def calc(full):
    methods=['omni','fov']+(['road'] if full else [])
    ref=read(A/'records'/('gap_all.json' if full else 'gap.json'))
    rows=[]
    for q in ref['rows']:
        i,name=q['raw'],q['view']
        c=report['source']['cameras'][name]
        v=views[i,c]
        s=np.load(v['semantic'])
        mm=selections(v)
        zones={'all_vegetation':zone(s==8),'all_vehicle':zone(np.isin(s,range(13,19))),
               'all_sky':zone(s==10),'box_road':zone(mm['box_road']),'removed':zone(mm['removed']),
               'vegetation':zone(mm['background']&(s==8))}
        folders=[W/old.name/'omni5'/f'{i:03d}_{name}.png', W/'s1_ablate_20261223/fov/job/holdout/pred'/f'{i:03d}_{c}.png',D/'road/job/holdout/pred'/f'{i:03d}_{c}.png']
        gt=canvas(np.array(Image.open(v['image']).convert('RGB'))).astype('d')
        diffs=[canvas(np.array(Image.open(f).convert('RGB'))).astype('d')-gt for f in folders[:len(methods)]]
        data={}
        for key,mask in zones.items():
            data[key]={}
            for size in (4,8,16):
                vals=np.array([decompose(a,mask,size) for a in diffs])
                for j,tag in enumerate(methods[1:],1):
                    assert abs(vals[j,0]-vals[0,0]-q['data'][tag][key]['gap'])<1e-7
                data[key][str(size)]=vals.tolist()
        rows.append(dict(raw=i,view=name,data=data))
    groups={}
    for name in ('left','front','right'):
        for period in ('early','late','all'):
            keys=[z for z in rows if z['view']==name and (period=='all' or (period=='early')==(z['raw']<100))]
            group={k:{str(l):np.mean([r['data'][k][str(l)] for r in keys],0).tolist() for l in [4,8,16]} for k in zones}
            groups[name+'_'+period]=group
            if period=='early' and name=='left' or period=='late' and name=='right':
                key='vegetation' if name=='left' else 'box_road'
                print(name,period,key,{l:np.round(np.array(d)[1:]-d[0],2).tolist() for l,d in group[key].items()})
    save(A/'records'/('texture_all.json' if full else 'texture.json'),dict(methods=methods,groups=groups,rows=rows,sha=sha(Path(__file__)),
        note='Channels in RGB byte units. [total, between-tile mean squared residual, within-tile variance] contributions to whole-image MSE. Masked per-channel tile means, non-overlapping 4, 8, 16, cut from fixed canvas origin. Low component includes smooth geometry and shadow errors.'))
if __name__=='__main__':calc('--full' in sys.argv)
