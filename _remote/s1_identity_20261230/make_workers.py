"""Specialize the sealed 597-view B6 launcher. The new run has its own input pins and 10K stop."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from build_runtime import *
def code(name,h):
    p=OLD/name
    assert sha(p)==h
    return p.read_text()
def generate(name,s):
    compile(s,name,'exec')
    p=HERE/name
    if p.exists():assert s==p.read_text()
    else:
        with p.open('x') as f:f.write(s)
def build():
    space()
    s=code('child597.py','df2395cbb3a55a94fafce73584361f76bd017098250b4849b076c03602c5ae88')
    s=s[:s.index('def prepare():')]+"""OLD=HERE.parent/'s1_vehicle_full_20261230'
sys.path[:0]=[str(HERE),str(OLD)]
from identity_gate import ready as quality_gate, enforce
def pins():
 from identity_gate import pins as current
 return current()
def valid_front(dual):
 # Keep native optics and the original dual renderer. Apply the same front-valid
 # mask to RGB at 960 and 480. Optical validity of side cameras remains unchanged.
 import inspect
 s=inspect.getsource(dual.losses)
 key="lens=None if historical_front(cam) else optical(cam.camera_name)"
 assert s.count(key)==1
 s=s.replace(key,"lens=up(cam.valid_pixels.to(rgb.device)) if historical_front(cam) else optical(cam.camera_name)")
 exec(compile(s,str(HERE/'child597.py'),'exec'),vars(dual))
"""+s[s.index('def bind('):]
    s=replace(s,'    info=all_rgb.install(tr)','    info=all_rgb.install(tr)\n    valid_front(tr._timing_rgb.base)')
    s=replace(s,'(441232,672078)',"(read(J/'seeds/native_selection.json')['total_after'],672078)")
    s=s[:s.index('def quality_gate(stage):')]+s[s.index('def main():'):]
    s=replace(s,' if a.prepare:prepare()',""" if a.prepare:
    if not __debug__ or LOCK.exists() or sys.argv[1:]!=['--prepare']:raise RuntimeError('Refuse repinning')
 elif not a.check:enforce(a.until,a.phase,a.out,a.parent)""")
    s=replace(s,"        sys.path.insert(0,str(HERE))\n        from history_binding import verify_read_only\n        verify_read_only(cur)","        assert read(LOCK)==cur")
    generate('child597.py',s)
    s=code('render_new.py','12b578cca61dddd83514d9f256d7dc8e6d23c456e61241fd0a101eb284e6ea34')
    s=replace(s,'    from history_binding import verify_read_only\n    verify_read_only(ch.pins())','    assert read(ch.LOCK)==ch.pins()')
    s=replace(s,'import render_hist597 as hist','import render_hist597 as hist\nhist.WORK=J')
    s=replace(s,"hook=hist.mod('new_dense_a3',hist.DENSE).Dense(tag,meta)","from pixel_audit import Contributions\n                hook=Contributions(tag,meta)")
    generate('render_new.py',s)
    generate('check_steps.py',code('check_steps.py','30f7b47ffe76bf03a1b90094f201138873a8a2c9ad06eb9a1240343865183e06'))
    s=code('sequence.py','a92036d01b2c30eeeae4e9ca1a922092539e56af83a1908dc28c57ef64d05bda')
    s='"""First tranche only. No route to 10,001 in this queue."""\n'+s[s.index('import sys'):s.index('def loop(')]
    s=s[:s.index('def score(')]+s[s.index('def checkpoint('):]
    s=replace(s,"ORDER=['R','5000','10000','15000','20000','25000']","ORDER=['R','5000','10000']")
    s+="""
def main():
    assert __debug__ and Path.cwd()==HERE and os.environ['CUDA_VISIBLE_DEVICES']==''
    queue,pilot,fit,*tasks=sys.argv[1:]
    assert all(re.fullmatch(r,s) for s,r in zip([queue,pilot,fit],['q[0-9]+','pilot[0-9]+','fit[0-9]+']))
    plan=['test_R','replay','test_SH','preview',*ORDER,'F10']
    assert tasks and tasks==plan[plan.index(tasks[0]):]
    pilot=J/pilot;fit=J/fit
    q=J/queue
    with (J/'sequence.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert read(ch.LOCK)==ch.pins()
        q.mkdir()
        write(q/'plan.json',dict(tasks=tasks,pilot=str(pilot),fit=str(fit),pid=os.getpid(),hardware=hardware(),code=sha(__file__)))
        try:
            monitor(q,'start',strict=True)
            for task in tasks:
                if task in ('test_R','replay','test_SH'):
                    stage(q,pilot,task)
                elif task=='preview':
                    run(q,'preview',[T,'-IBu','render_new.py','--checkpoint',checkpoint(pilot,'test_SH'),'--proof',pilot/'preview.json'])
                    from check_steps import check
                    result=check(pilot,'test_SH',kind='pilot')
                    assert result['cuda_seconds']>=600 and result['replay_updates']==11
                    write(pilot/'pass.json',dict(hardware=hardware(),verification=result,preview=sha(pilot/'preview.json')))
                    pilot_gate(pilot)
                elif task in ORDER:
                    pilot_gate(pilot)
                    if task=='R':
                        fit.mkdir()
                        write(fit/'gate.json',dict(pilot=str(pilot),gate=sha(pilot/'pass.json'),hardware=hardware()))
                    assert read(fit/'gate.json')==dict(pilot=str(pilot),gate=sha(pilot/'pass.json'),hardware=hardware())
                    stage(q,fit,task)
                    if task=='10000':
                        write(J/'STOP_AT_10000.json',dict(step=10000,fit=str(fit),checkpoint=ch.checkpoint(checkpoint(fit,'10000'))['sha256'],
                              hardware=hardware(),message='GPU read-only export then return to no-card for CPU diagnosis'))
                elif task=='F10':
                    assert read(J/'STOP_AT_10000.json')['checkpoint']==ch.checkpoint(checkpoint(fit,'10000'))['sha256']
                    run(q,'F10',[T,'-IBu','render_new.py','--checkpoint',checkpoint(fit,'10000'),'--tag','F10','--proof',fit/'F10.json'])
                    proof=read(fit/'F10.json')
                    assert proof['views']==597 and proof['updates']==0 and proof['status']=='PASS'
                    assert proof['manifest']==sha(J/'F10/manifest.json')
                    write(J/'READY_FOR_CPU.json',dict(queue=queue,checkpoint=proof['checkpoint'],boot=hardware()['boot'],step=10000,proof=sha(fit/'F10.json')))
                else:raise ValueError(task)
            monitor(q,'complete')
            write(q/'done.exit',0)
        except BaseException:
            write(q/'done.exit',1)
            raise
if __name__=='__main__':main()
"""
    generate('sequence.py',s)
if __name__=='__main__':build()
