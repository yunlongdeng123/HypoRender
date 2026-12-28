"""Check actual CUDA mute against the same 890 beam labels, and 8 paired deletion views."""
from road_near import *
import cv2
cv2.setNumThreads(1)
def compare(key):
    out=J/'coord'/key
    proof=read(out/'gpu.json')
    assert proof['checkpoint']==q['checkpoints'][1] and proof['optimizer_updates']==0 and proof['opacity_restored']
    assert sha(HERE/'witness67.json')==proof['selection'] and proof['source']==sha(HERE.parent/'test69.py')
    assert len(proof['uids'])==10 and len(proof['results'])==12
    grid=d.grids(d.load_meta());report={};plot=[];orig=inputs()
    for name,zkey,akey in [('static','static_z','static_alpha'),('visible','depth','alpha'),('delete','delete_z','delete_alpha')]:
        parts={}
        for i in d.FOUR:
            both=[]
            for j in (1,3):
                v=grid[i,j]['native'];x,y=v['x'],v['y']
                cam=d.CAM[j];stem=f'{i:03}_{cam}'
                before=road.sample(arms[1],i,cam)
                p=out/'depth'/(stem+'.npz')
                assert sha(p)==proof['results'][stem]['sha']
                with np.load(p) as f:
                    a=np.stack([l[akey][y,x] for l in (before,f)],axis=1)
                    delta=np.stack([l[zkey][y,x] for l in (before,f)],axis=1)-v['z'][:,None]
                both.append(dict(v,a=a,dz=delta))
            common,u,v=np.intersect1d(*[m['beam'] for m in both],assume_unique=True,return_indices=True)
            for j,n,ix in zip([1,3],both,[u,v]):parts[i,j]={k:w[ix] for k,w in n.items()}
        def summary(raws):
            f,r=[d.stack([parts[i,j] for i in raws]) for j in [1,3]]
            d.METHODS=('Z05','mute10')
            z=d.cross(f,r)
            good=lambda u:(u['a']>=.5)&(abs(u['dz'])<=.15+.025*u['z'][:,None])
            hit=good(f)&good(r)
            if name=='static' and raws==[69]:
                prior=np.ones(len(hit),bool)
                for j in [1,3]:
                    u=orig[69,j]
                    prior&=(u['a'][:,0]>=.5)&(abs(u['dz'][:,0])<=.15+.025*u['z'])
                for idx in range(len(hit)):
                    vals=[int(prior[idx]),int(hit[idx,0]),int(hit[idx,1])]
                    for v in (f,r):vals+=[int(v['x'][idx]),int(v['y'][idx]),round(float(v['z'][idx]),3),*v['dz'][idx].astype(float).round(3).tolist()]
                    plot.append(vals)
            z.update(gain=int((~hit[:,0]&hit[:,1]).sum()),lost=int((hit[:,0]&~hit[:,1]).sum()))
            return z
        report[name]={'all':summary(d.FOUR),**{str(i):summary([i]) for i in d.FOUR}}
        r=report[name]['all'];old=q['visible']['primary'][name]['inside_both']
        for k in ['both_ok','covered']:assert r['by_method']['Z05'][k]==old['by_method']['Z05'][k]
        print(name,r['n'],[(x['covered'],x['both_ok']) for x in r['by_method'].values()],r['gain'],r['lost'])
    assert len(plot)==386
    print('prior lost recovered',sum(a[0] and not a[1] and a[2] for a in plot))
    images={}
    for camera in ('CAM_FRONT','CAM_FRONT_RIGHT'):
        files=[out/'proof'/f'069_{camera}_{k}.png' for k in ('real','before','after')]
        a,b,c=[cv2.imread(str(f)) for f in files]
        assert a.shape==b.shape==c.shape==(640,960,3)
        images[camera]=dict(names=[p.name for p in files],hashes=[sha(p) for p in files],
           mean=float(abs(b.astype(float)-c).mean()),peak=int(abs(b.astype(float)-c).max()))
    save(HERE/'gpu69.json',dict(source=sha(__file__),path=str(out),proof=proof,result=report,images=images,plot=plot))
if __name__=='__main__':compare(sys.argv[1])
