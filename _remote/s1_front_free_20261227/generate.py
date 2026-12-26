"""Create an isolated continuation from the reviewed D scale driver. Refuse altered upstream files."""
from pathlib import Path
import hashlib,json
A=Path(__file__).resolve().parent
prev='s1_d_scale_20261227'
Z=A.parent/prev
meta=(Z/'records/verified.json').read_bytes()
assert hashlib.sha256(meta).hexdigest()=='959a9638ee229a42764ccd5b12ddd23125453a0f86c18bda0e855abc225eeb89'
frozen=json.loads(meta)['files']
def get(f):
    p=Z/f
    assert hashlib.sha256(p.read_bytes()).hexdigest()==frozen[f]
    return p.read_text()
def write(f,txt):
    p=A/f
    p.parent.mkdir(exist_ok=True,parents=True)
    if p.exists():assert p.read_text()==txt,f
    else:p.write_text(txt)
def change(text,pairs):
    for a,b in pairs:
        assert text.count(a)==1,a
        text=text.replace(a,b)
    return text
def tags(s):
    return s.replace("10k","F10").replace("15k","F15").replace(prev,A.name).replace("geometry/mass.py","metrics/mass.py")
write('fixed.py',get('fixed.py').replace('unchanged, pinned D model','pinned D model with one static front term')+"""
LEGACY=A.parent/'s1_d_scale_20261227'
OLD_RUN=W/LEGACY.name
""")
for p in ('start.sh','status.sh','reset_probe.py','colors/capture.py'):
    write(p,get(p) if p=='colors/capture.py' else tags(get(p)))
write('extend.py',change(tags(get('extend.py')),[
    ('with unchanged D optimizer and supervision','adding only a static front free-space term'),
    ('from fixed import *','from fixed import *\nfrom inject import install_front'),
    ('    main,=[n for n in ast.',"""    replace('            routed,clean=route(p,cam,routed,stats,b,shift,engineering)', '            routed,clean=route(p,cam,routed,stats,b,shift,engineering)\\n            if historical_front(cam):routed=add_front(p,cam,routed,stats,b)')
    main,=[n for n in ast."""),
    ("('replay',5100,5111)","('replay',5100,until)"),
    ("if kind=='replay':assert parent==","if kind=='replay':assert 5111<=until<=5300 and parent=="),
    ('    assert mem()>2700000000','    assert mem()>(1730000000 if b.step==5100 else 2420000000)'),
    ('    train.after_restore=after_restore','    install_front(train)\n    train.after_restore=after_restore')
]))
write('render.py',change(tags(get('render.py')),[
    ("    assert step==({'F10':10000,'F15':15000}[name] if not smoke else 5111)","    assert (5111<=step<=5300) if smoke else (step=={'F10':10000,'F15':15000}[name])"),
    ("collect=mod('scale_color',A/'colors/capture.py').collect","cap=mod('scale_color',A/'colors/capture.py')\n            cap.STEPS.update(F10=10000,F15=15000)\n            collect=cap.collect")
]))
f=tags(get('preflight.py'))
write('preflight.py',change(f,[
    ('    assert mem()>4500000000','    assert mem()>2490000000'),
    ('031600548610ccb18b45945eefa04336451c659644c0560c34437519510b8f10','fd537ae1e1e01556999aeb81a7b4fcf9b4c98755165f0804472a8e5c2e2b5cf9'),
    ('    sets=list(camera_sets())','    from inject import install_front\n    install_front(train)\n    sets=list(camera_sets())'),
    ('[5000,10000,15000],replay=[5100,5111]','[5000,10000],replay=[5100,"first active front step plus one or 5111, whichever is later"]')
]))
write('release.py',tags(get('release.py')).replace("('F10','F15')","('F10',)").replace("d['updates']==10000","d['updates']==5000"))
write('archive.py',tags(get('archive.py')).replace("('F10','F15')","('F10',)").replace("    target=mount()", "    meta.extend(sorted((A/'front').glob('*.py')))\n    meta.extend(sorted((A/'front').glob('*.json')))\n    target=mount()").replace('receipt=cold(p,False)','receipt=cold(p,True)'))
f=tags(get('launch.py'))
f=change(f,[
    ("5K to 10K, 10K to 15K","paired 5K to 10K"),
    ("    return {str(p.relative_to(A)):sha(p) for p in [A/k for k in","    files=[A/k for k in"),
    ("'colors/capture.py')]}","""'colors/capture.py','inject.py','preflight.py','release.py')]
    files+=sorted(p for p in (A/'front').rglob('*') if p.suffix in ('.py','.json'))
    return {str(p.relative_to(A)):sha(p) for p in files}"""),
    ("assert mem()>3150000000 and not out.exists()","assert mem()>(1850000000 if tag=='replay' else 2470000000) and not out.exists()"),
    ("    if minimum:assert proof", """    audit=[v for v in t if v['stats'].get('front_target',0)>0]
    assert all(v['camera_name']=='CAM_FRONT' and all(math.isfinite(x) for k,x in v['stats'].items() if k.startswith('front_') and isinstance(x,(int,float))) for v in audit)
    assert audit and any(v['stats'].get('front_free_opacity_grad_l2',0)>0 for v in audit)
    assert any(v['stats'].get('front_free_loss',0)>0 for v in audit)
    state=read(LEGACY/'records/run.json')['stages']['10k']
    old=OLD_RUN/'10k/job/formal_SH'
    assert sha(old/'steps.jsonl')==state['log']
    assert trace(t)==trace(rows(old)[first-5000:step-5000])
    if minimum:assert proof"""),
    ("s=dict(first=first+1","""s=dict(front_updates=len(audit),front_target_sum=sum(v['stats']['front_target'] for v in audit),
        front_loss_mean=sum(v['stats']['front_free_loss'] for v in audit)/len(audit),
        first=first+1"""),
    ("""        b,y,last=train('replay',cut,base/'replay',5111)
        assert trace(a[100:111])==trace(b) and len(b)==11
        drift=max(abs(u['loss']-v['loss']) for u,v in zip(a[100:111],b))
        assert drift<=.002,drift""","""        for state in sorted((base/'smoke').rglob('*.pt')):
            if state!=cut and not state.is_symlink() and (state.parent.name=='rolling' or state.name.startswith('complete_')):cold(state)
        until=max(5111,1+next(r['step'] for r in a[100:] if r['stats'].get('front_free_loss',0)>0))
        b,y,last=train('replay',cut,base/'replay',until)
        reference=a[100:until-5000]
        assert trace(reference)==trace(b) and len(b)==until-5100
        drift=max(abs(u['loss']-v['loss']) for u,v in zip(reference,b))
        aux=max(abs(u['stats'].get('front_free_loss',0)-v['stats'].get('front_free_loss',0)) for u,v in zip(reference,b))
        assert drift<=.002 and aux<=.0002,(drift,aux)"""),
    ("max_loss_difference=drift,preview=preview","max_loss_difference=drift,max_front_difference=aux,preview=preview"),
    ("    assert mem()>3150000000","    assert mem()>2470000000"),
    ("[('F10',10000),('F15',15000)]","[('F10',10000)]"),
    ("                ev=export(n,p,root)","                closed(dst)\n                assert mem()>840000000\n                ev=export(n,p,root)"),
    ("gpu=dev,updates=10000","gpu=dev,updates=5000"),
    ("for n in ('F10','F15')","for n in ('F10',)")
])
write('launch.py',f)

