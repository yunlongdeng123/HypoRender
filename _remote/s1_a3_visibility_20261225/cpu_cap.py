"""Actor-only diagnostic control on CPU. Changes principal axes only. No refit."""
from footprint import *
def main():
    prep=read(REC/'pre.json')
    logs=[read(REC/'p01.json')]
    rows=[]
    for i in FOUR+LATE:
        common=[]
        for k in ((1,3) if i in FOUR else (3,)):
            d=load(i,k,prep,logs)
            m,_=splat(i,k,d)
            old=sigma.copy()
            try:
                np.minimum(old,.1,out=sigma)
                q,_=splat(i,k,d)
            finally:sigma[:]=old
            x,y,z,o,_=d['rays'].T;x=x.astype(int);y=y.astype(int)
            sel=(o==0)&d['added'][y,x]
            road=(y[sel],x[sel])
            core=cv2.erode(((d['o']==4)&np.isin(d['sem'],range(13,19))&d['valid']).astype('B'),np.ones((5,5),'B'))>0
            cx,cy=d['common'][:,:2].astype(int).T
            common.append(np.stack([t[cy,cx]>=.5 for t in [d['a3'],m,q]]))
            row=dict(raw=i,k=k,n=int(sel.sum()),strong=[int((t[road]>=.5).sum()) for t in [d['a3'],m,q]],
                mean=[float(t[road].mean()) for t in [d['a3'],m,q]],core=int(core.sum()),
                low=[int((t[core]<.5).sum()) for t in [d['a3'],m,q]],
                core_mean=[float(t[core].mean()) for t in [d['a3'],m,q]])
            if k==3 and i in FOUR:row['common']=(common[0]&common[1]).sum(1).tolist()
            print(i,k,row['strong'],row['low'],row.get('common'))
            rows.append(row)
    save(REC/'cpu_cap.json',dict(rows=rows,order=['gpu_joint_base','cpu_a3_base','cpu_a3_10cm'],changed=int((sigma.max(1)>.1).sum()),count=len(sigma),cap_m=.1))
if __name__=='__main__':main()
