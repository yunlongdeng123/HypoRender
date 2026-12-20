"""Post-ReCam chroma stabilization experiment. Never overwrite an admission or change a grade."""
import sys
from runner import binding,read,sha,frame,rgb,require,CASES,request,result,D,write,normalize,temporal,code
from gates import cv2,np
from PIL import Image

def protect(q,v,m):
    # Smoothly constrain added red chroma to the current, pose-aligned source.
    # Leave luminance detail and the whole exterior untouched. No state or brake labels.
    def warm(a):
        r,g,b=a.astype('f').transpose(2,0,1)
        return r-(g+b)*.5
    support=cv2.dilate(np.where(m,warm(q),-255.).astype('f'),np.ones((3,3),'uint8'))
    excess=np.minimum(np.maximum(0.,warm(v)-np.maximum(0.,support)),np.maximum(0.,warm(v)))
    out=v.astype('f')-np.where(m,excess,0.)[...,None]*np.array([.701,-.299,-.299])
    out=np.uint8(np.clip(np.rint(out),0,255))
    require(np.array_equal(out[~m],v[~m]),'modified exterior')
    return out

def main(case):
    base=D/'runs/v1'/case
    prior=read(base/'summary.json')
    require(prior['stage']==case and prior['codes']==code(),'lineage')
    dest=D/'runs/chroma1'/case
    rows=[];prev=None
    bars=[binding(case,i) for i in CASES[case]]
    pairs=[ [b] for b in bars] if case=='probe' else [bars]
    for span in pairs:
        folder=base/('end%03d'%span[-1]['raw'])/'qwen_clean'
        ref=result(request(span,case,'qwen_clean',folder))
        for b,item in zip(span,ref['outputs']):
            i=b['raw']
            old,=[x for x in prior['records'] if x['arm']=='qwen_clean' and x['raw']==i]
            require(old['receipt']==sha(folder/'receipt.json') and i==item['raw'],'wrong output')
            q,v,m=rgb(b['source']),rgb(folder/('raw%03d.png'%i)),b['mask']
            out=protect(q,v,m)
            check=frame(rgb(b['native']),rgb(b['clean']),q,out,m)
            now=normalize(out,q,m)
            time=temporal(prev if case!='probe' else None,now)
            prev=now
            p=dest/('raw%03d.png'%i)
            dest.mkdir(parents=True,exist_ok=True)
            if not p.exists():Image.fromarray(out).save(p)
            require(np.array_equal(rgb(p),out),'stale correction')
            changed=int((v!=out).any(2).sum())
            # Reject original structural defects even if their colors have changed.
            faults=sorted(set(check['reject']+time['reject']+[r for r in old['reject'] if r!='novel_red']))
            if changed>.15*m.sum():faults.append('excessive_correction')
            rows.append(dict(raw=i,source=sha(b['source']),prior=item['sha256'],before=old['reject'],changed=changed,
                after=sha(p),audit=check,time=time,reject=faults,uses_future=item['uses_future']))
            print(i,old['reject'],'->',faults,changed,int(m.sum()))
    require([r['raw'] for r in rows]==CASES[case],'coverage')
    write(dest/'review.json',dict(code=sha(D/'chroma.py'),parent=sha(base/'summary.json'),
        rows=rows,review_only=True,policy_ticks=[],passes=sum(not r['reject'] for r in rows)))

if __name__=='__main__':
    assert sys.argv[1] in ('probe','short')
    main(sys.argv[1])
