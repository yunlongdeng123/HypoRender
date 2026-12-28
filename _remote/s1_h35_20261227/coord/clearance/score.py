"""Independent paired scoring on uncalibrated physical RGB, unchanged beam IDs and labels."""
import sys,os,math
from pathlib import Path
A=Path(__file__).resolve().parent
sys.path[:0]=[str(A.parents[1]/'eval'),str(A.parent/'guard')]
import metrics as m
from metrics import np,read,sha,J,cv2
from fixed import save
def road(roots,records):
    from road_near import d
    grid=d.grids(d.load_meta());d.METHODS=['raw','guard']
    out={}
    for layer,z,a in (('static','static_z','static_alpha'),('visible','depth','alpha'),('delete','delete_z','delete_alpha')):
        parts={}
        for i in d.FOUR:
            b=[]
            for j in (1,3):
                v=grid[i,j]['native'];x,y=v['x'],v['y']
                name=f'{i:03}_{d.CAM[j]}.npz'
                alpha=[];err=[]
                for root,rec in zip(roots,records):
                    p=root/'depth'/name
                    assert sha(p)==rec['depth'][name]
                    with np.load(p) as ar:
                        alpha.append(ar[a][y,x]);err.append(ar[z][y,x]-v['z'])
                b.append(dict(a=np.stack(alpha,1),dz=np.stack(err,1),**v))
            _,ix,iy=np.intersect1d(*[u['beam'] for u in b],assume_unique=True,return_indices=True)
            for j,p,ind in zip([1,3],b,[ix,iy]):parts[i,j]={k:u[ind] for k,u in p.items()}
        s=d.cross(*[d.stack([parts[i,j] for i in d.FOUR]) for j in (1,3)])
        assert s['n']==890
        s['raw069']=d.cross(parts[69,1],parts[69,3])
        out[layer]=s
    return out
def vehicle(roots,records,step):
    for root,rec in zip(roots,records):
        assert len(rec['rays'])==108
        for name,pin in rec['rays'].items():assert sha(root/'rays'/name)==pin
    rows=[]
    for row in m.prior['rows']:
        n=row['name'];i=row['raw']
        if row['usable']<30:continue
        px=[];est=[];imgs=[]
        for j in (1,row['side']):
            key=f'{i:03}_{m.CAMS[j-1]}.png'
            with np.load(m.O/'ref'/(n+'_'+str(j)+'.npz')) as f:
                coord=f['canvas'][f['valid']]
            part=[]
            for k,(root,rec) in enumerate(zip(roots,records)):
                path=root/'pred'/key if k or step==5000 else root/key
                pin=rec['files'][key] if k else rec['files'][key]['native']
                part.append(m.a.patches(m.a.gray(m.canvas(m.rd(path,pin))),coord))
            imgs.append(part)
        for k in [0,1]:
            b=m.detail(*[p[k] for p in imgs])
            px.append(float(b['px']) if b['ok'] else None)
            v=m.zfields(roots[k]/'rays',n,row['side']);gt=v['gt']
            ok=(v['alpha']>=.5)&(abs(v['z']-gt)<=.15+.025*gt)
            est.append(dict(both=int(ok.all(1).sum()),identity=int((v['owner']>=.5).all(1).sum())))
        rows.append(dict(name=n,px=px,stats=est))
    assert len(rows)==48
    def group(k):
        sel=[r['px'][k] for r in rows if None not in r['px']]
        return dict(success=sum(r['px'][k]!=None for r in rows),under2=sum((r['px'][k] or 0)<=2 and r['px'][k]!=None for r in rows),
            common=len(sel),mean=float(np.mean(sel)) if sel else None,
            **{a:sum(r['stats'][k][a] for r in rows) for a in ('both','identity')})
    return dict(summary=[group(i) for i in [0,1]],rows=rows)
def main(tag,key):
    stage=int(tag[1:])*1000
    folder=J/'coord/clearance'/tag/key
    base=J/'coord/eval/Z05' if stage==5000 else J/'scale_z'/str(stage)/'eval'
    a=read(base/'manifest.json');b=read(folder/'record.json')
    assert b['checkpoint']==a['checkpoint'] and b['base_manifest']==sha(base/'manifest.json')
    assert b['opacity_restored'] and b['optimizer_updates']==0 and b['source']==sha(A/'frozen.py')
    v={k:t for k,t in b.items() if k not in ['files','rays','depth','views']}
    v.update(receipt=sha(folder/'record.json'),evaluator=sha(__file__))
    if b['complete']:
        assert all(q['proceed'] for q in b['stages'][:2])
        obs=list(b['views'].values())
        assert len(obs)==117
        v['photo']=dict(changed=sum(bool(r['changed']) for r in obs),mae=np.mean([r['mae'] for r in obs],0).tolist(),
             psnr=np.mean(10*np.log10(255**2/np.array([r['mse'] for r in obs])),0).tolist(),switches=sum(r['switches'] for r in obs))
        v['vehicle']=vehicle([base,folder],[a,b],stage)
        v['road']=road([base,folder],[a,b])
        print(tag,v['photo'],v['vehicle']['summary'],v['road']['static']['by_method'])
    else:print('Screen ended before held-out scores',v['stages'])
    save(A/(tag+'_score.json'),v)
if __name__=='__main__':main(*sys.argv[1:])
