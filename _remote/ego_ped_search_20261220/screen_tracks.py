"""Screen measured WOD tracks without feeding labels to a planner. No images are synthesized."""
from pathlib import Path
import json, math, sys, numpy as np
FRONT=4.070
OFF=1.458
L,W=5.224,2.05

def scene(folder):
    d=json.loads((folder/'tracks.json').read_bytes())
    rows=d['frames']
    pos=np.array([x['pose'] for x in rows])
    pos[:,3]=np.unwrap(pos[:,3])
    times=np.array([(x['us']-rows[0]['us'])*1e-6 for x in rows])
    arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(pos[:,:2],axis=0),axis=1))]
    assert np.all(np.diff(times)>0) and np.all(np.diff(arc)>0)
    return d,rows,pos,times,arc

def path(pos,arc,ss):
    return np.column_stack([np.interp(ss,arc,a) for a in pos.T])
def speeds(arc,times,i):
    return (arc[i]-arc[i-5])/(times[i]-times[i-5])

def ego(x):
    return [x[0]+OFF*math.cos(x[3]),x[1]+OFF*math.sin(x[3]),x[3],L,W]
def obj(b):
    return [b[0],b[1],b[3],b[4],b[5]]
def bbox_sep(a,b):
    # 2D separating axes; positive if disjoint, not Euclidean clearance.
    x=b[0]-a[0]; y=b[1]-a[1]
    c=abs(math.cos(a[2]-b[2]));s=abs(math.sin(a[2]-b[2]))
    def sep(u,v):
        C=math.cos(u[2]); S=math.sin(u[2])
        return max(abs(C*x+S*y)-.5*(u[3]+c*v[3]+s*v[4]),abs(C*y-S*x)-.5*(u[4]+s*v[3]+c*v[4]))
    return max(sep(a,b),sep(b,a))

def scan(folder):
    d,rows,p,t,arc=scene(folder)
    out=[]
    hit={}
    for i in range(5,len(t)-10):
        v=speeds(arc,t,i)
        if v<1.:continue
        s=arc[i]+(t[i:]-t[i])*v
        q=path(p,arc,s)
        for k,r in enumerate(rows[i:]):
            if t[i+k]-t[i]>7 or s[k]>arc[-1]:break
            a=ego(q[k])
            touched=[]
            for key,o in r['objects'].items():
                b=o['box']
                if abs(b[2]-q[k,2]-.9)>2.5 or abs(b[0]-a[0])>b[4]+6 or abs(b[1]-a[1])>b[4]+6:continue
                if bbox_sep(a,obj(b))>0:continue
                touched.append(o['kind'])
                if o['kind']!=2:continue
                first=rows[i]['objects'].get(key)
                if not first:continue
                cam=first['views'].get('1')
                boxes=[item['objects'].get(key,{}).get('views',{}).get('1') for item in rows[i:i+k+1]]
                out.append(dict(actor=key,start=i,hit=i+k,speed=round(float(v),3),ttc=round(float(t[i+k]-t[i]),3),
                    pedestrian_lateral=round(float(b[1]-first['box'][1]),2),visibility_count=sum(bool(bx) for bx in boxes),
                    height=round(cam[3]-cam[1]) if cam else 0,angle=round(float((q[k,3]-p[i,3])*180/math.pi),2)))
            if touched:break
    for r in out:hit.setdefault(r['actor'],[]).append(r)
    print(folder,len(rows),'hits',len(out),'actors',len(hit))
    for k,arr in hit.items():
        print(k,len(arr),[(r['start'],r['hit'],r['speed'],r['height'],r['angle']) for r in arr[::max(1,len(arr)//6)]])
    (folder/'hits.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':
    for f in sys.argv[1:]:scan(Path(f))
