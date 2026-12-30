"""Isolate quantization only, before label gates or hypothetical upsampling."""
from pathlib import Path
import json,sys,os,hashlib
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parent/'s1_unified_20261223'),str(here.parent/'scene065_consistency_20261221')]
import clock_check as cc,geometry as g,numpy as np,cv2
def run():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
    groups={}
    for i,f in cc.records(*cc.SOURCES['065']):
        xyz,cp,_,_=g.returns(f,False)
        for c in f.context.camera_calibrations:
            if c.name not in g.CAM:continue
            j,k=np.nonzero(cp[:,:,0]==c.name)
            uv=cp[j,k,1:].astype('d')
            fx,fy,cx,cy,*d=c.intrinsic
            K=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
            p=cv2.undistortPoints(uv.reshape(-1,1,2),K,np.array(d),P=K)[:,0]*.5
            co=np.floor(p*.5+.5).astype('i4');hi=np.floor(p+.5).astype('i4')
            use=((co>=[0,0])&(co<[480,320])&(hi>=[0,0])&(hi<[960,640])).all(1)
            def unique(q):return len(np.unique(q[use,1]*960+q[use,0]))
            groups.setdefault(g.CAM[c.name],[]).append([len(uv),int(use.sum()),unique(co),unique(hi)])
        if i%50==0:print(i,flush=True)
    def report(m):
        n,v,a,b=map(int,np.sum(m,axis=0))
        return dict(views=len(m),cp=n,common_rays=v,pixels_480=a,pixels_960=b,increase_pct=100*(b/a-1))
    assert all(len(v)==199 for v in groups.values()) and len(groups)==3
    doc=dict(all=report(sum(groups.values(),[])),cameras={k:report(v) for k,v in groups.items()},
        source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),segment=g.SOURCE,
        method='TOP first return camera projections, common rectified in-bounds before semantic, visibility and training selection. Unique rounded sites counted per view. No upsampling or assumption that all sites are valid depth targets.')
    print(doc)
    dest=here/'resolution.json';s=json.dumps(doc,indent=1)+'\n'
    if dest.exists():assert dest.read_text()==s
    else:dest.write_text(s)
if __name__=='__main__':run()
