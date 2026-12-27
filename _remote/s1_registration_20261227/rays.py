"""Recover the optical depths for the exact rays from the published registration test."""
from readout import m,sc,A,W,sha,read,save,Path,np,io
import inspect,struct,geometry as g,alignment as a,hashlib
B=Path(__file__).resolve().parent
O=W/B.name
def run():
    assert __debug__ and not Path('/dev/nvidia0').exists()
    for f in (m.V/'geometry.py',m.V/'alignment.py',m.Z/'motion/index.json'):assert sha(f)==sc.PINS[f]
    assert sha(A/'records/readout.json')=='ef48eeda83def4c7f1d50d5e7a6265eb0c543a444b9e7b48ed09728f9ae1346a'
    frozen=[r for r in read(A/'records/readout.json')['units'] if r['actor']!='static']
    motion=g.read(g.D/'motion/index.json')['rows']
    fun=inspect.getsource(g.project).split("    seg=support")[0]
    scope=dict(vars(g))
    exec(fun+"    return idx[visible],z[visible],canvas[visible]\n",scope)
    src=Path(g.read(g.S/'data/receipt.json')['source'])
    hash0=hashlib.sha256()
    paths={};units=[]
    d=O/'ref';d.mkdir(parents=True,exist_ok=True)
    with src.open('rb') as f:
        for i in range(199):
            header=f.read(12)
            n=struct.unpack('<QI',header)[0]
            buf=f.read(n+4);hash0.update(header+buf)
            want=[r for r in frozen if r['raw']==i]
            if not want:continue
            frame=g.pb.Frame.FromString(buf[:-4])
            xyz,cp,beam,t=g.returns(frame,False)
            owner,vel=g.moving(frame,xyz)
            cams={c.name:scope['project'](i,frame,c,xyz,cp,t,vel) for c in frame.context.camera_calibrations if c.name in g.CAM}
            with np.load(io.BytesIO(g.check(g.D/f'motion/{i:03}.npz',motion[i]['sha256']))) as z:
                for row in want:
                    pair,actor=row['pair'],row['actor']
                    k={'FR':3,'LF':2}[pair]
                    tag=next(o for o,v in g.aliases.items() if v==actor)
                    p=z[pair];p=p[p[:,4]==tag]
                    assert len(p)==row['n']
                    valid=a.valid(p[:,:2])&a.valid(p[:,2:4])
                    assert (valid.sum()>=30)==(row['px'] is not None)
                    name=f'{i:03}_{pair}_{actor}'
                    row=dict(row,name=name,tag=tag,side=k,usable=int(valid.sum()))
                    units.append(row)
                    for j,start in [(1,0),(k,2)]:
                        ind,dep,uv=cams[j]
                        lookup={b:r for r,b in enumerate(beam[ind])}
                        ids=np.array([lookup[int(t)] for t in p[:,6]])
                        assert np.all(owner[ind[ids]]==tag)
                        np.testing.assert_array_equal(uv[ids].astype('f'),p[:,start:start+2])
                        native=2*((uv[ids]+[.5,38.5])/[832/480,555/320]-.5)
                        assert np.all((native>=1)&(native<[959,639]))
                        view=f'{i:03}_{g.CAM[j]}'
                        rec=f'{name}_{j}.npz'
                        np.savez(d/rec,uv=native,z=dep[ids],beam=p[:,6],core=p[:,5].astype(bool),valid=valid,tag=tag,canvas=p[:,start:start+2])
                        paths.setdefault(view,{})[rec]=sha(d/rec)
        hash0.update(f.read())
    assert len(units)==54 and hash0.hexdigest()==g.SOURCE
    save(d/'index.json',dict(rows=units,paths=paths,segment=g.SOURCE,source=sha(__file__),motion=sha(g.D/'motion/index.json')))
    print('paired',len(units),len(paths),sum(x['usable'] for x in units if x['usable']>=30))
if __name__=='__main__':run()
