"""Fixed measured-pixel test. Same sensor exposure in a new rig, no matching on candidate images.
Metric is a static, view-dependent diagnostic, not a measurement of target-view RGB ground truth.
"""
from audit_lock import s,cv,P,G,J,np,load_json,digest,require,grey,Path,sys
from s1_stream import MODEL
from real_inputs import native_grid
import json

def hp(a):
    v=a.astype('f')
    return cv.GaussianBlur(v,(3,3),.65)-cv.GaussianBlur(v,(0,0),3.)

def fixed(scene,c,i):
    index,ticks,plans,receipt=scene
    v=index[i,c]
    K,T=s.camera(index,ticks,i,c,0.)
    d=np.asarray(plans[i]["ego_delta_map_m"])
    A=s.veto_mask(ticks[i],K,T,v['exposure_offset_ms']*.001)[0]
    def path(key):
        return s.pinned(Path(v[key]),v["input_sha256"][key])
    with np.load(path("depth")) as a:z=a['depth']
    source=cv.imread(str(path("image")),0)
    A|=cv.imread(str(path("instance")),-1)>0
    ok=(z>=2.5)&(z<65)&(cv.imread(str(path('valid')),0)>0)
    ok&=np.isin(np.load(path("semantic")),[0,1,2,3,4,5,6,7])
    ok&=(cv.dilate(A.astype('uint8'),np.ones((7,7),'uint8'))==0)
    # Prevent an isolated laser return on a discontinuity from validating a high-contrast edge.
    count=cv.boxFilter(ok.astype('f'),-1,(5,5),normalize=False)
    hi=cv.dilate(z,np.ones((5,5),'uint8'))
    lo=cv.erode(np.where(z>0,z,1000.),np.ones((5,5),'uint8'))
    ok&=(count>=3)&(hi-lo<.08*z)
    y,x=np.where(ok)
    points=np.c_[x,y,np.ones(len(x))]@np.linalg.inv(K).T*z[y,x,None]-d@T[:3,:3]
    uv=points@K.T;uv=uv[:,:2]/uv[:,2:]
    u,w=np.rint(uv).astype(int).T
    good=(u>=5)&(u<475)&(w>=28)&(w<292)&(points[:,2]>2.)
    x,y,u,w,uv=x[good],y[good],u[good],w[good],uv[good]
    # Z-buffer within the original fixed source. Keep one return per projected pixel.
    pix=w*480+u
    order=np.lexsort((points[good,2],pix))
    keep=order[np.r_[True,np.diff(pix[order])!=0]]
    geo,_=s.fuse(*scene,i,c)
    seen=cv.dilate(geo['forbid'].astype('uint8'),np.ones((7,7),'uint8'))==0
    depth=geo['z_m'][w,u]
    k=seen[w,u]&((depth==0)|(points[good,2]<=depth+.25))
    # Fixed set of textured points; no response from a method can remove one.
    reference=hp(source)[y,x]
    selected=keep[k[keep]&(np.abs(reference[keep])>=3)]
    return reference[selected],uv[selected],np.linalg.norm(uv[selected]-np.c_[x,y][selected],axis=1)

def measure(t):
    a,b=t.T
    return dict(n=len(a),mae=round(float(np.abs(a-b).mean()),4),
           cosine=round(float(a@b/max(1e-8,np.linalg.norm(a)*np.linalg.norm(b))),4))

def main():
    proof=J/'screen/aa1a9ed9a488/four.json'
    data=load_json(s.pinned(proof,'f67208b5b27669172c4da29c6751bb095d38fd12c86fcd0976257d3761d7c0b3'))
    require(data['checkpoint']==MODEL and data['case']=='right10','case')
    scene=s.geometry()
    info=dict(method='Observed same-time static LiDAR, depth-screened, textured high-pass samples. Candidate-blind points. Cosine higher is better. 35K training may include these views.',code=digest(__file__),bundle=digest(proof),rows=[],pooled={},release=False)
    for c in s.CAMS:
        pools={}
        for i in s.FOUR:
            ref,uv,shift=fixed(scene,c,i)
            r,=[d for d in data['rows'] if d['raw']==i and d['camera']==c]
            pairs=load_json((G if c=='front_right' else P)/'tri'/c/'0/pair.json')['rows'][i]
            compare={k:pairs[k] for k in ('condition','source')}
            compare['final']=load_json(G/f'tri/joint01/{c}/frames.json')['rows'][i]
            compare['final_lock']=r['final_lock']
            scores={}
            for method,d in compare.items():
                stamp=r['sha256'].get(method,r['final_lock']['sha256'])
                bgr=cv.imread(str(s.pinned(Path(d['path']),stamp)))
                on_grid,_=native_grid(bgr)
                if len(uv)==0:continue
                result=cv.remap(hp(grey(on_grid)*255.),uv.astype('f').reshape(-1,1,2),None,cv.INTER_LINEAR).ravel()
                t=np.c_[ref,result]
                pools.setdefault(method,[]).append(t)
                scores[method]=measure(t)
            info['rows'].append(dict(camera=c,raw=i,n=len(ref),scores=scores))
        info['pooled'][c]={k:measure(np.concatenate(t)) for k,t in pools.items()}
        print(c,info['pooled'][c],flush=True)
    dest=proof.parent/'fixed.json'
    if dest.exists():require(load_json(dest)==info,'changed metrics')
    else:dest.write_text(json.dumps(info,allow_nan=False,sort_keys=True)+'\n')
    print(digest(dest))

if __name__=='__main__':main()
