"""Offline raw075 intervention, no controls. Start from drivingeditor, then exec the UniAD venv."""
import os,sys,json,hashlib
from pathlib import Path
import cv2,numpy as np
D=Path(__file__).resolve().parent
J=D.parent
U=J/'uniad'
L=J/'work/diff115/L1'
R=J/'recamguard'
def read(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def bind(arm):
    sys.path.insert(0,str(R))
    import runner as g
    b=g.binding('probe',75)
    assert read(b['source'].parent/'receipt.json')['approved'] is True
    assert not g.inspect_input(b)[0]['reject']
    path=b['source']
    h=dict(qwen=b['card']['admission'])
    if arm=='qwen_clean':
        base=R/'runs/v1/probe'
        summary=read(base/'summary.json')
        assert summary['stage']=='probe' and summary['codes']==g.code() and not summary['offline_replay_ticks']
        row,=[x for x in summary['records'] if x['arm']==arm and x['raw']==75]
        assert not row['reject'] and not row['uses_future'] and row['latest_input']==75
        root=base/'end075'/arm
        req=g.request([b],'probe',arm,root)
        out,=g.result(req)['outputs']
        path=root/'raw075.png'
        assert row['receipt']==sha(root/'receipt.json') and row['sha256']==out['sha256']==sha(path)
        assert not g.assess(req,g.result(req),[b],None)[0][0]['reject']
        h.update(summary=sha(base/'summary.json'),recam=row['receipt'])
    return dict(path=str(path),sha256=sha(path),checks=h,arm=arm)

def rgb(i,meta):
    src=L/f'raw{i:03}'
    sens=read(src/'sensor.json')
    h=hashlib.sha256()
    for k in ('front','front_right','front_left'):
        p=src/(k+'.png')
        assert sha(p)==sens['views'][k]['sha256']
        if k=='front' and i>=60:
            p=Path(meta['path']) if i==75 else src/'recam.png'
            if i==75: assert sha(p)==meta['sha256']
        x=cv2.imread(str(p))
        assert x.shape==(320,480,3)
        h.update(cv2.resize(x,(1600,900)).tobytes())
    return h.hexdigest()

def run(meta,control):
    import probe as t
    sys.path.insert(0,str(U))
    import serve,pose101,torch
    from audit_pose import rows
    sc=t.world.Scene()
    torch.cuda.set_per_process_memory_fraction(4096*2**20/torch.cuda.get_device_properties(0).total_memory)
    pose101.activate()
    agent=serve.Agent()
    st=t.install(agent.model.module)
    init=read(L/'driver.json')
    reset=agent.reset(init['token'])
    assert all(init[k]==v for k,v in reset.items()) and reset['weight']==t.WEIGHT
    verified=[]
    for r,q in rows(sc,L):
        i=q['raw']
        assert i==len(verified)*5 and i<=75
        if i>=60:q['views']['front']['path']=meta['path'] if i==75 else str(L/f'raw{i:03}/recam.png')
        assert rgb(i,meta)==meta['pixels'][i//5]
        st.clear();st.update(keep=.35,active=.35)
        ans=agent.run(q)
        assert ans['bgr_sha256']==meta['pixels'][i//5]
        step=t.analyze(sc,r,ans,st)
        old=control['steps'][i//5]
        if i<75:
            assert ans['tracks']==r['uniad']['tracks'] and step==old
            verified.append(i)
            continue
        assert len(verified)==15
        dist=np.linalg.norm(np.array(step['plan'])-np.array(old['plan']),axis=1)
        doc=dict(intervention=meta,code=sha(Path(__file__)),baseline=sha(D/'gpu_recam.json'),
            exact_history=verified,policy_forwards=16,closed_loop=False,applied_actions=0,
            eligible_for_live_use=False,single_frame=True,history_17_recam=False,latest_source=75,
            model=t.WEIGHT,comparison_m=dist.tolist(),first3_max_m=float(dist[:3].max()),result=step)
        t.write(D/('isolated075_'+meta['arm']+'.json'),doc)
        print('validated',meta['arm'],step['id0'],step['occ']['hit'],dist.tolist(),flush=True)
        return
    raise RuntimeError('No raw075')

if __name__=='__main__':
    assert __debug__
    arm=sys.argv[1]
    assert arm in ('qwen','qwen_clean')
    control=read(D/'gpu_recam.json')
    assert control['verified_steps']==20 and control['source']==sha(L/'rollout.json') and control['preflight']==sha(D/'preflight.json')
    if sys.argv[2:]==['--internal']:
        assert os.environ.get('ISOLATED075')
        run(json.loads(os.environ['ISOLATED075']),control)
    else:
        assert sys.argv[2:] in ([],['--gpu'])
        meta=bind(arm)
        meta['pixels']=[rgb(i,meta) for i in range(0,76,5)]
        assert meta['pixels'][:15]==[r['bgr'] for r in control['steps'][:15]]
        assert meta['pixels'][15]!=control['steps'][15]['bgr']
        print('CPU OK',arm,meta['pixels'][15],flush=True)
        if '--gpu' in sys.argv:
            env=dict(os.environ,ISOLATED075=json.dumps(meta),PYTHONDONTWRITEBYTECODE='1',
                PYTHONPATH=f'{U}/mmdetection3d-1.0.0rc6:{U}/repo',MPLCONFIGDIR=str(D/'mpl'),
                OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='0',
                TMPDIR=str(D/'tmp'),NUMBA_CACHE_DIR=str(D/'numba'),XDG_CACHE_HOME=str(D/'cache'))
            p=str(U/'venv/bin/python')
            os.chdir(U/'repo')
            os.execve(p,[p,'-Bu',str(D/'isolated075.py'),arm,'--internal'],env)
