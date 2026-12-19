"""Build lightweight, time-aligned policy reviews. Videos contain only actually rendered triplets."""
from audit import *
import cv2
cv2.setNumThreads(1)
def rnd(a):return np.round(a,5).tolist()
def geom(s,i,a):
    def corners(k):
        x,y,yaw=a[k];l,w=s.dims[i][k][:2]
        return np.array([[l/2,w/2],[l/2,-w/2],[-l/2,w/2],[-l/2,-w/2]])@rot(yaw).T+[x,y]
    distance=[s.lane(p,'46') for p in corners('a17')]
    sep=sat(*[np.r_[a[k],s.dims[i][k][:2]] for k in ('ego','a17')])
    return dict(edge=rnd([min(distance),max(distance)]),sat=round(float(sep),4))
def check_tracks(s,i,row):
    """Post hoc nearest unique visible vehicle matching; no data is fed back to the driver."""
    ego=s.rear(i,row['actors']['ego'])
    origin=ego[:2,3]
    axis=ego[:2,:2]@np.array([[0.,1.],[-1.,0.]])
    mapping=dict(s.log[i],**row['actors'])
    xy={n:(np.array(v[:2])-origin)@axis for n,v in mapping.items() if n!='ego' and s.dims[i][n][0]>2.}
    k='a17';candidates=[]
    for b in row['uniad']['tracks']:
        p=np.array(b['box'][:2])
        if b['label']!=0 or b['score']<.30:continue
        nearest=min(xy,key=lambda n:np.linalg.norm(xy[n]-p))
        if nearest==k and np.linalg.norm(xy[k]-p)<=2.5:
            candidates.append([b['score'],b['id'],*p,np.linalg.norm(xy[k]-p)])
    return dict(match=rnd(max(candidates)) if candidates else None,gt=rnd(xy[k]),ntracks=len(row['uniad']['tracks']))
def video(d,frames,out):
    tmp=out.with_suffix('.partial.mp4')
    cmd=['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-video_size','1440x320',
        '-framerate','10' if frames[1]['raw']==1 else '2','-i','-','-an','-threads','3','-c:v','libx264','-pix_fmt','yuv420p',
        '-preset','veryfast','-crf','16','-g','5','-movflags','+faststart',str(tmp)]
    p=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    for r in frames:
        imgs=[cv2.imread(str(d/('raw%03d'%r['raw'])/(k+'.png'))) for k in CAMS]
        if 'diffused_front' in r.get('uniad',{}):
            repaired=d/('raw%03d'%r['raw'])/'recam.png'
            assert h(repaired.read_bytes())==r['uniad']['diffused_front']
            imgs[1]=cv2.imread(str(repaired))
        if 'plan' in r:
            bgr=b''.join(cv2.resize(imgs[k],(1600,900)).tobytes() for k in [1,2,0])
            assert h(bgr)==r['uniad']['bgr_sha256']
        p.stdin.write(np.concatenate(imgs,axis=1).tobytes())
    p.stdin.close();assert p.wait()==0
    cap=cv2.VideoCapture(str(tmp));count=0
    while True:
        ok,img=cap.read()
        if not ok:break
        assert img.shape==(320,1440,3)
        count+=1
    cap.release();assert count==len(frames)
    tmp.replace(out)
    return dict(file=out.name,count=count,sha256=h(out.read_bytes()),bytes=out.stat().st_size)
def review(name,subset=None):
    d=ROOT/'work'/name;out=d/'export';s=Scene()
    if subset:
        out=d/('preview_'+str(len(subset)));out.mkdir(exist_ok=True)
        checks=dict(settings=read(d/'settings.json'),cases={},contrast={})
        rows0={};records={}
        for key in subset:rows0[key],checks['cases'][key],records[key]=audit(d,key,s)
        if 'base' in rows0 and 'L1' in rows0:checks['contrast']['base__L1']=compare(rows0['base'],rows0['L1'])
        write(out/'hashes.json',records)
        write(out/'checks.json',checks)
    else:checks=read(out/'checks.json')
    result=dict(name=name,cases={},media={},checks=h((out/'checks.json').read_bytes()))
    for k,receipt in checks['cases'].items():
        rows=read(d/k/'rollout.json')['states']
        assert receipt['rollout_sha']==h((d/k/'rollout.json').read_bytes())
        every=[];matches=[];times=[]
        for i,r in enumerate(rows):
            assert i==r['raw']
            a=dict(s.log[i],**r['actors'])
            info=dict(raw=i,t=round(s.t[i],5),v=round(r['speed'],5),gap=round(r['gap_m'],4),lane=round(r['ego_to_lane_m'],4),
              cars={n:rnd(a[n]+list(s.dims[i][n][:2])) for n in ['ego','a17','a3','a9','a20','a7','a0'] if n in a},
              **geom(s,i,a))
            if 'applied' in r:
                z=r['applied']
                info.update(acc=round(z['accel'],5),steer=round(z['steer'],5))
            if 'plan' in r:
                info.update(plan=rnd(r['plan']),**check_tracks(s,i,r))
                if 'diffused_front' in r['uniad']:info.update(recam=True)
                if info['match']:matches.append(i)
                if checks['settings']['args'].get('pose'):
                    q=r['uniad']['pose_check']
                    assert q['raw']==i and q['history']==(i>0)
                    times.append(q['max_error'])
            if 'sensor' in r: info.update(pixels=r['sensor']['px']['a17'])
            if 'smart' in r:
                info.update(a3=decision(r)['token'],a17=decision(r,'a17').get('mode'))
            every.append(info)
        inputs=[r for r in rows if 'sensor' in r]
        assert [x['raw'] for x in inputs]==list(range(0,len(rows)-1,1 if checks['settings']['args'].get('all_views') else 5))+[len(rows)-1]
        if checks['settings']['args'].get('diffuse'):
            inputs=[r for r in inputs if 'plan' in r or r is rows[-1]]
        meta=video(d/k,inputs,out/(name+'_'+k+'.mp4'))
        result['media'][k]=meta
        weight=read(d/k/'driver.json')['weight'] if (d/k/'driver.json').exists() else '6ff75dfae3a7aaa036e474cdf308ed8190d89dcb09445d9d63efb1931da1eee9'
        if checks['settings']['args'].get('v101'):assert weight.startswith('0ad0c2f5dc')
        result['cases'][k]=dict(rows=every,matches=matches,weight=weight,pose_err=max(times) if times else None,
            inputs_checked=receipt['uniad'],ticks=[r['raw'] for r in inputs],
            invade=next((r['raw'] for r in every if r['edge'][0]<=0),None),
            entered=next((r['raw'] for r in every if r['edge'][1]<=0),None))
        print(k,len(matches),len(inputs)-1,weight[:7],min(r['sat'] for r in every),flush=True)
    result['lines']={k:rnd(p[::3]) for k,p in s.lanes.items()}
    write(out/'trace.json',result)
if __name__=='__main__':review(sys.argv[1],sys.argv[2:])
