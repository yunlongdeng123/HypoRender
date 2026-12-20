"""Run the native paired simulation after a verified 35K. No power action in this process."""
import argparse, fcntl, json, math, os, subprocess as sp, sys, time, traceback
from pathlib import Path
from worker import H,E,Q,sha,read,write,checked,BASE_SHA,KEY
from queue35 import wait_gpu
from PIL import Image
import numpy as np

PAIR=E/'physics/pair.json'
PIN='bf3dc81b1e0055f1a1fe7f5a83331b678962ebb0458d0c5b6b4d035e77d79c01'
review=E/'native35_v4'
state=E/'post.json'
stages={'four':[0,42,60,68],'clip':list(range(60,77)),'full':list(range(81))}

def note(label,**kw):
    d=dict(state=label,ts=time.time(),pid=os.getpid(),**kw)
    write(state,d)
    print(json.dumps(d),flush=True)

def checkpoint():
    note('wait_formal')
    while not (H/'formal.json').exists():
        q=read(H/'queue.json')
        if q['state']=='needs_review':raise RuntimeError(q['error'])
        time.sleep(30)
    proof=read(H/'formal.json')
    path=checked(Path(proof['checkpoint']))
    assert path.parent.parent==H and path.parent.name.startswith('formal_')
    assert proof['formal_updates']==proof['draws']==35000 and proof['new_updates']==30000
    assert proof['initial']==BASE_SHA and proof['binding']==KEY and proof['sha256']==sha(path)
    assert read(str(path)+'.json')['step']==35000 and proof['person_updates']>1131
    body=review/'body35.json'
    if not body.exists():
        sp.run([sys.executable,'-B',str(E.parent/'scene065_articulated_prep_r2/check_body.py'),str(path),str(body)],check=True)
    assert read(body)['sha256']==proof['sha256'] and read(body)['step']==35000
    return path

def render(stage,ck,out):
    prog=E/'renderer/render_pair.py'
    cmd=[sys.executable,'-B','-u',str(prog),'--job',str(Q),'--states',str(PAIR),
        '--out',str(out),'--stage',stage,'--checkpoint',str(ck),'--scale','2','--observer','--resume']
    if (out/'manifest.json').exists():return
    while True:
        wait_gpu_local()
        with (review/(stage+'.log')).open('a') as log:
            p=sp.Popen(cmd,stdout=log,stderr=sp.STDOUT,cwd=E)
            note('rendering',stage=stage,worker=p.pid)
            rc=p.wait()
        if not rc:return
        last=(review/(stage+'.log')).read_text(errors='replace')[-2048:]
        if rc not in (-9,137) and 'out of memory' not in last.lower() and 'CUBLAS_STATUS_ALLOC_FAILED' not in last:
            raise RuntimeError(last[-960:])
        note('memory_retry',stage=stage)
        time.sleep(60)

def wait_gpu_local():
    from queue35 import usable
    while usable()<20000:
        note('waiting_for_gpu')
        time.sleep(45)

def verify_frames(stage,ck,out):
    d=read(out/'manifest.json')
    assert d['checkpoint_digest']==read(str(ck)+'.json')['sha256'] and d['checkpoint']['step']==35000
    assert (d['width'],d['height'])==(960,640) and d['inputs']['states']==PIN and d['stage']==stage
    assert d['mode']=='s1_native' and d['fps']==10
    assert set(d['cameras'])=={'left','front','right','observer'}
    assert all(sha(E/'renderer'/p)==v for p,v in d['source'].items())
    assert sha(out/'manifest.json')==read(out/'checks.json')['manifest_sha256']
    rows=d['rows']
    assert [(r['step'],r['branch']) for r in rows]==[(s,b) for s in stages[stage] for b in ('plain','yield')]
    ref={}
    if stage!='four':
        for st in (['four'] if stage=='clip' else ['four','clip']):
            ref.update({(r['raw'],r['branch']):r for r in read(review/st/'manifest.json')['rows']})
    repeated=0
    points={}
    for r in rows:
        assert r['raw']==70+r['step']
        b=r['branch']
        for v,t in r['views'].items():
            path=out/t['path']
            assert sha(path)==t['sha256'] and t['max_projection_error_px']<.05 and t['max_root_error_m']<.0001
            with Image.open(path) as f:
                assert f.size==(960,640) and f.mode=='RGB'
                img=np.asarray(f)
                assert img.std()>1
            if (r['raw'],b) in ref:
                assert ref[r['raw'],b]['views'][v]['rgb_sha256']==t['rgb_sha256']
                repeated+=1
            for key,a in t['actors'].items():
                assert math.isfinite(a['visible_mass']) and math.isfinite(a['isolated_mass'])
                if not a['visible_pixels']:continue
                points.setdefault(key,[]).append((b,v,r['step'],a['visible_pixels']))
                if stage=='four' and v in ('front','observer'):
                    assert a['deleted_owner_peak']<1e-5
                    if a['visible_pixels']>=25:assert a['delete_pixels']>0
    for k in ('a9','a20','ped31'):
        assert {x[0] for x in points.get(k,[])}=={'plain','yield'},k
    contact=[r for r in rows if r['step']==68]
    assert len(contact)==2
    assert contact[0]['views']['front']['rgb_sha256']!=contact[1]['views']['front']['rgb_sha256']
    report=dict(stage=stage,checkpoint=d['checkpoint_digest'],pair=PIN,mode=d['mode'],frames_per_branch=len(rows)//2,
                triplet_frames=3*len(rows),observer_frames=len(rows),repeatable_rgb=repeated,
                visible_views={k:len(v) for k,v in points.items()},manifest=sha(out/'manifest.json'),
                contact_visibility={r['branch']:{v:{k:a['visible_pixels'] for k,a in t['actors'].items()}
                    for v,t in r['views'].items()} for r in contact},human_review=None)
    write(review/(stage+'_checked.json'),report)
    return report

def main():
    assert __debug__ and sha(PAIR)==PIN
    review.mkdir(exist_ok=True)
    ck=checkpoint()
    for name in stages:
        dest=review/name
        render(name,ck,dest)
        proof=verify_frames(name,ck,dest)
        note('verified_outputs',stage=name,manifest=proof['manifest'])
        if name=='full':break
        # A successful numerical check alone cannot decide appearance.
        approval=review/(name+'_visual.json')
        note('await_visual',stage=name,manifest=proof['manifest'])
        while not approval.exists():time.sleep(10)
        assert read(approval)['manifest']==proof['manifest'] and read(approval)['pass'] is True
    note('ready_for_review',manifest=proof['manifest'])

if __name__=='__main__':
    with (E/'after35.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:main()
        except Exception as exc:
            note('needs_review',error=str(exc)[-950:])
            traceback.print_exc()
            raise
