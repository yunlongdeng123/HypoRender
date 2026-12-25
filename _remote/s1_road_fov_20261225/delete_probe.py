"""Colour response to deleting a3 on the held visible road pixels. No edited ground truth."""
from pathlib import Path
import sys, numpy as np
from PIL import Image
A=Path(__file__).resolve().parent
sys.path.insert(0,str(A.parent/'s1_side_audit_20261225'))
import history_probe as h
def main():
    mask=h.diagnostic_roads()
    root=h.W/A.name/'road/job/holdout'
    rows=[]
    manifest=h.read(root/'manifest.json')
    expected=h.read(A/'records/history_pair.json')['alignment']['delete']
    for row in expected:
        i=row['raw']
        c=h.g.CAM[3]
        v=h.g.V[i,c]
        m=mask[i,3]&(h.g.support(v,'instance')==4)
        assert m.sum()==row['a3_road']['n']
        x=next(x for x in manifest['views'] if (x['raw'],x['camera'])==(i,c))
        imgs=[]
        for sub,k in [('pred','output'),('delete','delete_a3')]:
            p=root/sub/f'{i:03d}_{c}.png'
            assert h.sha(p)==x[k]['sha256']
            imgs.append(np.asarray(Image.open(p)).astype('d'))
        diff=abs(imgs[0]-imgs[1]).mean(2)
        assert abs(diff[m].mean()-row['a3_road']['mae'])<1.e-7
        gt=h.rgb(v)[:,:,::-1].astype('d')
        err=np.stack([abs(y-gt).mean(2) for y in imgs],2)
        dep=np.load(v['depth'])['depth']
        result=dict(raw=i)
        for name,sel in [('road',m),('depth',m&(dep>.5)&(dep<80)),('changed',m&(diff>5)),('outside',mask[i,3]&~m)]:
            if not sel.any():continue
            result[name]=dict(n=int(sel.sum()),change=float(diff[sel].mean()),mae=err[sel].mean(0).tolist(),better=float((err[sel,1]<err[sel,0]).mean()))
        rows.append(result)
    out=dict(rows=rows,summary={},source=h.sha(Path(__file__)),checkpoint=manifest['checkpoint'],
        note='On original held road only. Same GT throughout. a3 removal changes composite ordering and shadow together. Diagnostic of coupling, not proof of ownership or correct edits.')
    for k in ('road','depth','changed','outside'):
        vals=[r[k] for r in rows if k in r]
        if vals:out['summary'][k]=dict(n=sum(z['n'] for z in vals),frames=len(vals),changed=float(np.mean([z['change'] for z in vals])),mae=np.mean([z['mae'] for z in vals],0).tolist())
    h.save(A/'records/deletion.json',out)
    print(out['summary'])
if __name__=='__main__':main()
