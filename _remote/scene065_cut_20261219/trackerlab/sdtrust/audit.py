"""Verify that decisions, control, world, renderer and images form a chronological chain."""
import sys,json,hashlib,math
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent;T=D.parent;J=T.parent
sys.path[:0]=[str(J),str(T/'bev065'),str(T)]
import world as w,physics,verify_geom,baseline
from run import Tracker,MODEL
from inputs import CV_ORDER
import cv2
cv2.setNumThreads(1)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def compact(v):
    if isinstance(v,dict):return {k:compact(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [compact(x) for x in v]
    if isinstance(v,(np.floating,float)):return round(float(v),7)
    return v
def verify(sc,root,name):
    folder=root/name;res=w.read(folder/'rollout.json')
    assert not res['cut'] and res['sensor']==MODEL and res['case']==name and res['device']=='cuda'
    diag=w.read(folder/'report.json')
    assert diag==baseline.measure(res,sc,name)
    rows=res['states'];full=[];samples=[];controls=0;receipts=0;plans=0;max_pose=0.
    tr=Tracker()
    for i,r in enumerate(rows):
        assert r==w.read(folder/'steps'/('%03d.json'%i))
        if i<=10:ego=sc.log[i]['ego'];v,rate=sc.motion(i)
        assert ego==r['actors']['ego'] and v==r['speed'] and rate==r['rate']
        actors=dict(sc.log[i],ego=ego)
        assert w.obj_hash(actors)==r['state']
        full.append(actors)
        if i==10 and name in ('warm','both'):
            tr.acc=2*(v-sc.motion(9)[0])/(sc.t[10]-sc.t[8])
            tr.steer=math.atan(w.WB*rate/v)
        if i%5==0 or i==len(rows)-1:
            d=folder/f'raw{i:03d}';p=d/'sensor.json';s=w.read(p)
            assert sha(p)==r['receipt'] and s['actors']==r['actors'] and s['checkpoint']==MODEL and s['raw']==i
            assert not s['diffusion'] and s['renderer']=='native_35k_gpu'
            for a in s['actors']:assert s['actors'][a]==actors[a]
            assert set(s['views'])=={'front_left','front','front_right'}
            max_pose=max(max_pose,s['camera_error'])
            for k,cam in s['views'].items():
                assert sha(d/(k+'.png'))==cam['sha256'] and Path(cam['path'])==d/(k+'.png')
            receipts+=1
            if i<len(rows)-1:
                digest=hashlib.sha256()
                for key in CV_ORDER:
                    source=cv2.imread(str(d/(key+'.png')))
                    assert source.shape==(320,480,3)
                    if name in ('iso','both'):
                        ratio=1600/480
                        shift=(ratio-1)*.5
                        A=np.array([[ratio,0,shift],[0,ratio,shift+.5*(900-320*ratio)]])
                        image=cv2.warpAffine(source,A,(1600,900),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
                        assert np.array_equal(image,cv2.imread(str(folder/(f'{i:03d}_'+key+'.png'))))
                    else:image=cv2.resize(source,(1600,900),interpolation=cv2.INTER_LINEAR)
                    digest.update(image)
                assert digest.hexdigest()==r['input']['bgr']
                assert r['input']['raw']==i
                tr.set_plan(r['plan'],ego,v)
                plans+=1
        if 10<=i<len(rows)-1:
            dt=sc.t[i+1]-sc.t[i];a=tr.command(ego,v,sc.t[i]-sc.t[i-i%5],dt)
            assert a==r['applied']
            ego,v,rate=w.advance(ego,v,a['accel'],a['steer'],dt)
            controls+=1
        if i>=10:
            z=baseline._measure(sc,r,i)
            samples.append([i,z['right_vs_log_m'],z['right_lane_m'],z['yaw_vs_log_deg'],z['speed_mps'],
                            z['steer_right_deg'],z.get('plan_right_1s_m'),z.get('plan_world_1s_m')])
    independent=verify_geom.audit(sc,full,{'ego','a17','a3'})
    h=independent['first']
    if h:
        assert res['terminal_hits'] and h['raw']==len(rows)-1 and h['pair']==sorted(res['terminal_hits'][0][:2])
        h['nominal_s']=(h['raw']-1+h['fraction'])/10
    else:assert not res['terminal_hits'] and len(rows)==81
    assert plans==res['input_count'] and receipts==res['render_count']
    return dict(name=name,report=diag,controls=controls,receipts=receipts,plans=plans,max_pose=max_pose,
                independent=independent,sha=sha(folder/'rollout.json'),series=samples)
def main():
    sc=w.Scene();root=J/'work/sdtrust'/sys.argv[1]
    names=['baseline','iso','warm','both']
    if len(sys.argv)>2:names=sys.argv[2:]
    live={k:verify(sc,root,k) for k in names}
    print([(k,v['plans'],v['controls'],v['independent']['first']) for k,v in live.items()])
    if not (root/'done.json').exists() or len(names)<4:return
    done=w.read(root/'done.json')
    assert done['code']==sha(D/'feedback.py') and all(done['cases'][k]['sha']==live[k]['sha'] for k in live)
    data=dict(root=str(root.relative_to(J)),done=done,columns=['raw','log_delta_right','lane_right','yaw_delta_deg','speed_mps','steer_right_deg','plan_local_1s','plan_map_1s'],
      live=live,sources={str(p.relative_to(J)):sha(p) for p in [D/'audit.py',D/'queue.sh',D/'resident.py',D/'slot.py',J/'world.py',J/'run.py',
      T/'bev065/verify_geom.py',T/'sparsedrive/adapter.py',J/'sensor/service.py']})
    (D/'live.json').write_text(json.dumps(compact(data),separators=(',',':'),allow_nan=False))
if __name__=='__main__':main()
