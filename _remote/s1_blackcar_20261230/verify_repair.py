"""Re-score the actual front labels at the same occlusion-tested laser returns."""
from pathlib import Path
import numpy as np, cv2,hashlib,json,sys
import continuity as c
import repair as r
here=Path(__file__).resolve().parent
seen={}
original=c.project
def record(v,*args,**kw):
    z=original(v,*args,**kw)
    k=(v['raw'],v['camera'])
    assert k not in seen
    seen[k]=z[1:3]
    return z
def check(p):
    assert p.is_file()
    return cv2.imread(str(p),0)
def audit():
    c.project=record
    try:base=c.scan(range(199))
    finally:c.project=original
    ref=json.loads((here/'continuity.json').read_bytes())
    assert base['lidar_sha256']==ref['lidar_sha256'] and base['front_png_sha256']==ref['front_png_sha256']
    out=[]
    for i,row in enumerate(base['views']['CAM_FRONT']):
        lm=r.get(i)
        flag=(i in r.P)
        if flag:
            post,new,delta,_,_=r.correction(i)
            if delta.any() and '--check-files' in sys.argv:
                stem=f'0065{i:03}.png'
                assert np.array_equal(post,check(r.OUT/'mask/mask_0/Annotations'/stem)[::4,::4])
                assert np.array_equal(new,check(r.OUT/'dynamic_masks/dynamic_mask_0'/stem))
        else:post=lm;delta=np.zeros_like(lm,dtype=bool)
        ids,pix=seen[i,'CAM_FRONT']
        right,rp=seen[i,'CAM_FRONT_RIGHT']
        v=json.loads((c.R/'config_C.json').read_bytes())
        if i==0:views={(v['raw'],v['camera']):v for v in json.loads(Path(v['front3_views']).read_bytes())}
        rs=c.view_masks(views[i,'CAM_FRONT_RIGHT'],i,3,hashlib.sha256())[0]
        fr=lm[pix[:,1],pix[:,0]]==4
        fixed=post[pix[:,1],pix[:,0]]==4
        rr=rs[rp[:,1],rp[:,0]]==4
        both,fi,ri=np.intersect1d(ids,right,return_indices=True)
        assert len(ids)==row['visible'] and row['hit']==int(fr.sum())
        m0=int((fr[fi]&rr[ri]).sum());m1=int((fixed[fi]&rr[ri]).sum())
        assert m1>=m0 and np.all(fixed[fr])
        out.append(dict(raw=i,px=int(delta.sum()),visible=len(ids),old=int(fr.sum()),new=int(fixed.sum()),
                        common=len(both),old_both=m0,new_both=m1))
    def summarize(rs):
        return {k:sum(row[k] for row in rs) for k in out[0] if k!='raw'}
    result=dict(front='legacy native 480',actor=4,method_sha=hashlib.sha256((here/'repair.py').read_bytes()).hexdigest(),
       test='manual RGB silhouette interiors checked on depth-filtered exclusive a3 laser returns, no replacement of nonzero identities',
       all=summarize(out),changed=summarize([r for r in out if r['px']]),rows=out)
    assert result['all']['new']>result['all']['old'] and result['all']['new_both']>result['all']['old_both']
    if '--check-files' in sys.argv:
        f=here/'verified_repair.json'
        if f.exists():assert json.loads(f.read_bytes())==result
        else:f.write_text(json.dumps(result,separators=(',',':')))
    print(result['all'],result['changed'])
    for i in (78,79,80,97,109):print(out[i])
if __name__=='__main__':audit()
