"""Check the rendered silhouette independently of distant flank intensities."""
from full_pole_eval import (OUT,HERE,CASES,FIT_SHA,read,require,sha,inputs,pixel,a,g,np,cv2,save)
from pathlib import Path


def trace(img,m):
    # Full-profile fit determines the broad search area independently per image.
    # Within each row find the two steepest opposing gradients and refine the
    # peaks continuously. Use no adjacent rows as temporal/positional targets.
    coarse=m['x_px']
    width=m['width_px']
    radius=int(np.ceil(width*1.5))
    left=max(0,int(coarse)-radius)
    right=min(832,int(coarse)+radius+1)
    rgb=img[a.Y,left:right].astype('f')
    tone=cv2.transform(rgb,np.array([[.78,.38,-.16]],dtype='f'))
    tone=cv2.GaussianBlur(tone,(5,3),.85)
    grad=cv2.Sobel(tone,cv2.CV_32F,1,0,ksize=3,scale=.125)
    y=np.arange(len(grad))
    v=np.arange(left+1,right-1)
    def edge(direction):
        mask=((v-coarse)*direction>0)&((v-coarse)*direction<width*1.1)
        slope=-grad*direction
        j=np.argmax(np.where(mask,slope[:,1:-1],-np.inf),axis=1)+1
        p,c,n=slope[y,j-1],slope[y,j],slope[y,j+1]
        x=left+j+.5*(n-p)/np.maximum(2*c-p-n,.001)
        return x,(c>=4)&(p<=c)&(n<=c)
    l,vl=edge(-1)
    r,vr=edge(+1)
    width=r-l
    x=(r+l)*.5
    ok=vl&vr&(width>=5)&(width<=39)
    return tuple(np.where(ok,v,np.nan) for v in [x,width])


def report(img,m,geo):
    x,w=trace(img,m)
    stats=a.morphology((x,w))
    t=a.morphology(tuple(np.where(geo[2][a.Y]>-1.74,v,np.nan) for v in [x,w]))
    stats['shaft_kink_px']=t['kink_px']
    stats['shaft_step_px']=t['step_px']
    return {k:stats[k] for k in ['x_px','width_px','step_px','kink_px','shaft_step_px','shaft_kink_px','p95_px','coverage']}


def evaluate(case,receipt):
    rows=read(receipt['path'],receipt['sha256'])['rows']
    _,d,c,s,f,_=inputs(case)
    fit=read(HERE/'lateral_surface01/review.json',FIT_SHA)['pole']['fit']
    observations=[]
    for row in rows:
        if not row['changed']:
            continue
        i=row['raw']
        geo=g.project(d[i],fit)
        item=dict(raw=i)
        for tag,ref in [('native',c[i]),('qwen',s[i]['source']),('before',f[i]),('after',row)]:
            item[tag]=report(pixel(ref),row[tag],geo)
            item[tag]['x_error_px']=a.rnd(abs(item[tag]['x_px']-item['native']['x_px']))
        observations.append(item)
    # Also inspect the largest original half-contrast kink in the four-frame probe.
    probe=rows[58]
    y=probe['after']['kink_y']
    centre=int(round(probe['after']['x_px']))
    image=pixel(probe)
    reference=a.tracks(image,centre)
    derivative=trace(image,probe['after'])
    samples=[]
    def sides(t,i):
        return [a.rnd(t[0][i]+sign*t[1][i]/2) for sign in (-1,+1)]
    for row in range(y-9,y+10):
        j=row-a.Y0
        samples.append(dict(y=row,half_height=sides(reference,j),gradient=sides(derivative,j)))
    summary={}
    for tag in ['before','after']:
        summary[tag]={k:a.rnd(np.mean([r[tag][k] for r in observations])) for k in observations[0][tag]}
    return dict(rows=observations,mean=summary,raw058_kink=samples)


if __name__=='__main__':
    p=OUT/'full.json'
    h=sha(p)
    source=read(p,h)['results']
    path=OUT/'edges.json'
    save(path,dict(full_sha256=h,code=sha(Path(__file__)),
                   method='Independent opposing horizontal Sobel peaks in each measured image, no frame history.',
                   results={case:evaluate(case,source[case]) for case in CASES}))
    print(path,sha(path))
    for case,stats in read(path)['results'].items():
        print(case,stats['raw058_kink'][::9])
