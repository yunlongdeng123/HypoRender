"""Assemble independent B2 and B1+B2 stages from the published B1 template on Youyun."""
import hashlib,json,sys,subprocess
from pathlib import Path
A=Path(__file__).resolve().parent
R=A.parents[2]
W=Path('/root/autodl-tmp/_wsjob')
K=R/'_remote'/'s1_vehicle_knn_20261229'
L=K.parent/'s1_vehicle_lr_20261228'
prefix={'P':('s1_vehicle_staged_20261229','B2'),'Q':('s1_vehicle_joint_20261229','B1+B2')}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def origin(p):
    rel=str(p.relative_to(R))
    git=subprocess.check_output(['git','-C',str(R),'show','d38593c3a6cb4690116a06610a9b717e744efddd:'+rel])
    assert git==p.read_bytes(),p
    return git.decode()
def out(p,text):
    d=text.encode()
    if p.exists():
        if p.read_bytes()==d:return
        assert p.name in ('preflight.py','whole.py','rescue_road.py','screen.py','launch.py','queue.sh','tail_actor.py','post5.sh','seal.py') and p.parent.name in [x[0] for x in prefix.values()]
        assert not (W/p.parent.name/'test/job').exists()
        p.write_bytes(d)
    else:
        p.parent.mkdir(exist_ok=True,parents=True)
        p.write_bytes(d)
    if p.suffix=='.py':compile(text,str(p),'exec')
def edit(text,a,b):
    assert text.count(a)==1,(a,text.count(a))
    return text.replace(a,b)
def setup(key):
    target,arm=prefix[key]
    joint=key=='Q'
    B=K.parent/target
    J=W/target
    J.mkdir(parents=True,exist_ok=True)
    for folder in ['records','score/records']:(B/folder).mkdir(parents=True,exist_ok=True)
    def tx(s):
        return s.replace(K.name,target).replace('K05',key+'05').replace('K10',key+'10').replace("'K%02d", "'"+key+"%02d")
    out(B/'position_lr.py',origin(K/'position_lr.py'))
    out(B/'actor_scale.py',origin(K/'actor_scale.py'))
    out(B/'staged.py',origin(K/'future/staged.py'))
    plan=json.loads(origin(A.parent/'design.json'))
    base=json.loads(origin(K/'design.json'))
    assert base['baseline_sha256']['10000']==plan['receipts']['B0']['sha256']
    out(B/'design.json',json.dumps(dict(scene='065',arm=arm,tag=key+'05',baseline='B0',
        baseline_sha256=base['baseline_sha256'],fixed_reference='Z',source=sha(A.parent/'design.json'),
        method=plan['arms'][arm],calendar=plan['fixed'],common='B0 dynamic position schedule and matched sampling',
        changes=['absolute-step dynamic capacity release']+(['actor-frame initial scales'] if joint else [])),indent=2)+'\n')
    s=origin(K/'launch.py')
    s=edit(s,s.splitlines()[0],'"""'+arm+'. Low position learning rate, staged growth from scratch."""')
    s=edit(s,"'score/cpu.sh','design.json'","'score/cpu.sh','design.json','staged.py'")
    s=edit(s,'            position_lr.install(tr,out)','''            position_lr.install(tr,out)
            import staged
            assert Path(staged.__file__).resolve()==B/'staged.py'
            staged.install(tr,out)
            assert tr.native.densify._staged''')
    s=edit(s,'dict(branch=name,scale_code=',f'dict(arm="{arm}",staged_sha=sha(B/"staged.py"),actor_knn={joint},branch=name,scale_code=')
    s=edit(s,"    assert rows[0]['step']==600 and all(sum(t['after'])<=997952 for t in rows)", """    import staged
    capture=[r for r in base.rows(path/'capacity.jsonl') if r['event']]
    assert [t['step'] for t in rows]==[r['step'] for r in capture]
    assert rows[0]['step']==600
    for t,r in zip(rows,capture):
        assert sum(t['after'])==r['after']<=r['cap']==staged.cap(r['step'])
        assert r['actors']==t['actors'] and r['qualified']==t['qualified']
        assert sum(t['before_cap'])-r['after']==sum(sum(x) for x in r['pruned']['capacity_prune'].values())""")
    if not joint:
        s=edit(s,"            if tag in ('formal_R','test_R'):actor_scale.install(tr.ResearchActors,out)","            assert not getattr(tr.ResearchActors.canonicalize,'local_scale',False)")
        s=s[:s.index('def verify_init')]+"""def verify_init(root,stage):
    assert not list(root.glob('*/actor_scale.json'))
    assert not read(root/stage/'intervention.json')['actor_knn']
    return sha(root/stage/'init_applied.json')
"""+s[s.index('def run(name):'):]
    out(B/'launch.py',tx(s))
    pre=origin((K if joint else L)/'preflight.py')
    pre=edit(pre,"event,=topology(Path(tmp))","event,=base.rows(Path(tmp)/\u0027topology.jsonl\u0027)")
    pre+="""
import staged
staged.install(t,out)
assert t.native.densify._staged
assert staged.cap(600)==835015 and staged.cap(5100)==916483
assert staged.cap(10100)==957217 and staged.cap(12600)==997952
assert not torch.cuda.is_initialized()
print('Staged policy and position schedule installed on native trainer')
"""
    out(B/'preflight.py',tx(pre))
    for n in ['score/bridge.py','score/cpu.sh','score/summary.py','score/dual.py','score/fixed_pair.py',
              'eval_lr.py','whole.py','rescue_road.py','stage_geometry.py','overlap.py','screen.py','receipt.py',
              'queue.sh','seal.py','post5.sh','tail_actor.py']:
        s=origin(K/n)
        if n=='score/fixed_pair.py':
            s=s.replace("'ZLK'","'ZL"+key+"'").replace("tag[0]=='K'", "tag[0]=='"+key+"'")
        if n=='receipt.py' and not joint:
            s=edit(s,"    report['scale']=read(h/('test_R' if tag=='test' else 'formal_R')/'actor_scale.json')","    assert not list(h.glob('*/actor_scale.json'))")
        if n=='seal.py':
            s=edit(s,"link=p.parent.name=='rolling' or (not smoke and p.name=='restore_probe_complete.pt')","link=p.is_symlink() or (p.stat().st_nlink==1 and (smoke or p.parent.name=='rolling' or p.name=='restore_probe_complete.pt'))")
            s=edit(s,"B/'launch.py',B/'position_lr.py'","B/'launch.py',B/'staged.py',B/'position_lr.py'")
            s=edit(s,"'finished.json','steps.jsonl'","'finished.json','steps.jsonl','topology.jsonl','capacity.jsonl','lr.jsonl'")
        if n=='post5.sh':
            s=s[:s.index('(\n    test -s drift_2000')]+s[s.index('rc=0'):]
            s=s.replace('$crops $drift $archive','$crops $archive')
            s='\n'.join(l for l in s.splitlines() if 'scale_trace' not in l)+'\n'
        if n=='queue.sh':
            s=edit(s,'echo "GPU_DONE"',"""export EXPECTED_BOOT="$S1_BOOT"
if ! test -s screen_K05.json;then
    echo screen_K05 > "$J/current"
    "$T" -Bu screen.py K05 "$id" >"$J/$id.screen.log" 2>&1
fi
test -s tail_actor_K05.json
echo "GPU_DONE" """.rstrip())
        if n=='screen.py':
            s=edit(s,'            metrics=probe(b,actors,events)',"""            metrics=probe(b,actors,events)
            if tag=='K05':
                import tail_actor
                tail_actor.audit(b,tag,out)""")
        if n=='tail_actor.py':
            s=s.replace("'K10':J","'K10':J,'K05':J")
            s=edit(s,"    path=base/'scale_z/10000/run/complete_010000.pt'","    step=int(tag[1:])*1000\n    path=base/'scale_z/10000/run/complete_010000.pt' if step==10000 else base/'K05/job/formal_SH/complete_005000.pt'")
            s=edit(s,"cert['step']==10000 and m['formal']","cert['step']==step and (m['formal'] if step==10000 else m['source']==sha(B/'score/bridge.py'))")
            s=edit(s,"    assert m['views_sha']==sha(z.VIEWS) and m['plan']==sha(z.BUILD) and m['runtime']==str(z.R)","    if step==10000:assert m['views_sha']==sha(z.VIEWS) and m['plan']==sha(z.BUILD)\n    else:assert m['plan']==sha(z.BUILD) and m['views']==117\n    assert m['runtime']==str(z.R)")
            s=s.replace('b.step==10000','b.step==int(tag[1:])*1000').replace('updates=0,step=10000','updates=0,step=b.step').replace('c.restore(path,10000,out)','c.restore(path,int(tag[1:])*1000,out)')
        if n in ['rescue_road.py','whole.py']:
            s=s.replace(sha(K/'score/fixed_pair.py'),sha(B/'score/fixed_pair.py'))
        out(B/n,tx(s))
    print(arm,B,J)
if __name__=='__main__':
    assert __debug__
    for k in ('P','Q'):setup(k)
