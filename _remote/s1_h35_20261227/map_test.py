"""Check the Waymo per-frame map drift vector against the same matches as heldout.py."""
import heldout as h
from heldout import e,read,save,sha,np,Path,CAMS
import sys,inspect
sys.path.insert(0,str(e.HERE.parent/'s1_nearfield_20261227/lidar'))
import extract as raw
def shifts():
    data=Path(read(raw.old/'data/receipt.json')['source'])
    out=[];hash0=raw.hashlib.sha256()
    with data.open('rb') as f:
        for i in range(199):
            header=f.read(12);n=raw.struct.unpack('<QI',header)[0]
            buf=f.read(n+4);hash0.update(header);hash0.update(buf)
            fr=raw.pb.Frame.FromString(buf[:-4])
            assert fr.HasField('map_pose_offset') and fr.context.name=='15021599536622641101_556_150_576_150'
            p=fr.map_pose_offset
            out.append([p.x,p.y,p.z])
        assert not f.read()
    assert hash0.hexdigest()==raw.SOURCE
    return np.array(out)
def main():
    ofs=shifts(); off=read(e.HERE/'clone/space.json')['offset_m']
    z=-np.interp(np.arange(199),e.TRAIN,[off[str(i)] for i in e.TRAIN])
    a=z-z[0];b=ofs[:,2]-ofs[0,2]
    print('corr',np.corrcoef(a[e.TRAIN],b[e.TRAIN])[0,1])
    old=read(e.HERE/'heldout.json')
    code=inspect.getsource(e.pair).split('    base=residual')[0]
    assert code.count('shift=t+[0,0,h]')==1
    code=code.replace('shift=t+[0,0,h]','shift=t+h')+'    return [residual(v) for v in dz]\n'
    exec(code,h.module)
    rows=[];order=['old','map_xyz','map_z','fit_z','map_xy_fit_z','double_z']
    for r in old['rows']:
        i,j=r['i'],r['j'];d=ofs[j]-ofs[i];v=np.array([0,0,z[j]-z[i]])
        vals=h.module['pair'](i,j,r['cam'],[0,d,d*[0,0,1],v,d*[1,1,0]+v,v+d*[0,0,1]])
        meds=np.median(vals,axis=1).round(4).tolist()
        assert len(vals[0])==r['n'] and meds[0]==r['old'][0] and meds[3]==r['adjust'][0]
        rows.append(dict(i=i,j=j,cam=r['cam'],baseline=r['baseline'],n=r['n'],p50=meds,under2=[int((t<2).sum()) for t in vals]))
    summary={}
    for lab,keep in [('early',lambda r:r['i']<55 and r['baseline']>2),('moving',lambda r:r['baseline']>2),('late',lambda r:r['i']>=100),('all',lambda r:True)]:
        for c in [*CAMS,'all']:
            sel=[r for r in rows if keep(r) and (c=='all' or r['cam']==c)]
            if not sel:continue
            vals=np.array([r['p50'] for r in sel]);n=sum(r['n'] for r in sel)
            stats=dict(units=len(sel),matches=n,median_px=np.median(vals,0).round(5).tolist(),mean_px=vals.mean(0).round(5).tolist(),better=(vals<vals[:,0:1]).sum(0).tolist(),under2=(np.sum([r['under2'] for r in sel],0)/n).round(5).tolist())
            summary[lab+'_'+c]=stats
            if c=='all':print(lab,stats)
    save(e.HERE/'map.json',dict(source=raw.SOURCE,script=sha(__file__),matches=sha(e.HERE/'heldout.json'),map_xyz=ofs.round(7).tolist(),
        z_fit_from_raw0=a.round(6).tolist(),corr_train=np.corrcoef(a[e.TRAIN],b[e.TRAIN])[0,1],order=order,summary=summary,rows=rows,
        notes='Map offset used as supplied per frame. Camera translations are hypothetical tests of the same drift. Fit-Z interpolated from the 160 train times. The double-Z arm deliberately adds both estimates as a negative control. No new fit or changed images.'))
if __name__=='__main__':main()

