"""Matched histories on the actual ReCam branch; analysis only, no vehicle control."""
from review import *
from diagnose import score_plan
def main(name):
    folder=ROOT/'work'/name/'L1';seq=read(folder/'rollout.json')['states']
    out=folder.parent/'paired_replay';out.mkdir()
    s=Scene();policy=Service('uniad',out,'launch_pose101.sh');cases={}
    # Fixed screen region. No owner, depth, actor pose or tracking boxes define the edit.
    y,x=np.indices((320,480))
    weight=np.minimum(np.clip((124-abs(x-240))/16,0,1),np.clip((y-144)/16,0,1))[:,:,None]
    try:
        for mode in ['repaired','off','lower_center','outside']:
            policy.call(dict(op='reset',token=h((str(out)+mode).encode())[:24]))
            rows=[]
            for r in seq:
                if 'plan' not in r:continue
                i=r['raw']
                d=folder/f'raw{i:03}';proof=read(d/'sensor.json')
                q=sense(s,i,proof,r['actors']['ego'],r['speed'],r['rate'])
                if r['uniad'].get('diffused_front'):
                    target=d/'recam.png'
                    if mode=='repaired':q['views']['front']['path']=str(target)
                    if mode in ('lower_center','outside'):
                        orig=cv2.imread(str(d/'front.png'))
                        rep=cv2.imread(str(target))
                        w=weight if mode=='lower_center' else 1.-weight
                        path=out/(mode+f'_{i:03}.png')
                        assert cv2.imwrite(str(path),np.rint(orig*(1-w)+w*rep).astype(np.uint8))
                        q['views']['front']['path']=str(path)
                ret=policy.call(q)
                if mode=='repaired' or i<60:
                    assert ret['bgr_sha256']==r['uniad']['bgr_sha256'] and ret['plan']==r['plan']
                    assert ret['tracks']==r['uniad']['tracks']
                tracker=Tracker()
                if i>=10:
                    tracker.set_plan(ret['plan'],r['actors']['ego'],r['speed'])
                    if i>10:tracker.acc=seq[i-1]['applied']['accel'];tracker.steer=seq[i-1]['applied']['steer']
                    ctrl=tracker.command(r['actors']['ego'],r['speed'],0,s.t[i+1]-s.t[i])
                else:ctrl=None
                replay=dict(r,plan=ret['plan'],uniad=ret)
                sample=dict(raw=i,pose_state=r['state'],rgb=ret['bgr_sha256'],ctrl=ctrl,plan=ret['plan'],
                    match=check_tracks(s,i,replay)['match'],
                    intersects=[k['raw'] for k in score_plan(s,replay) if max(k['held'],k['tangent'])<0])
                rows.append(sample)
            cases[mode]=rows
            print(mode,[(x['raw'],round(x['match'][0],3) if x['match'] else None) for x in rows if x['raw']>=60],flush=True)
    finally:policy.close()
    stats={}
    for k,items in cases.items():
        assert all(l['pose_state']==r['pose_state'] for l,r in zip(items,cases['off']))
        delta=np.linalg.norm(np.array([r['plan'] for r in items])-np.array([r['plan'] for r in cases['off']]),axis=-1)
        stats[k]=dict(late_matches=[r['raw'] for r in items if r['raw']>=65 and r['match']],
            max_plan_delta_m=float(delta.max()),max_near_delta_m=float(delta[:,:3].max()),
            min_delta_accel=min(r['ctrl']['accel']-l['ctrl']['accel'] for r,l in zip(items,cases['off']) if r['raw']>=60))
    print(stats,flush=True)
    write(out/'matched.json',dict(source=h((folder/'rollout.json').read_bytes()),script=h(Path(__file__).read_bytes()),
          frozen=True,committed_actions=0,stats=stats,arms=cases))
if __name__=='__main__':main(sys.argv[1])
