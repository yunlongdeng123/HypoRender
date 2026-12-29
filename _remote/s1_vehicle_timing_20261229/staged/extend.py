"""Prepare the independent low-resolution extension without changing any 5K training file."""
from prepare import *
def extend(key):
    target,arm=prefix[key]
    joint=key=='Q'
    B=K.parent/target
    def tx(s):
        return s.replace(K.name,target).replace('K05',key+'05').replace('K10',key+'10').replace("'K%02d","'"+key+"%02d")
    s=origin(K/'extend/child.py')
    s=edit(s,"actor_scale=sha(B/'actor_scale.py'),position_lr=","staged=sha(B/'staged.py'),actor_scale=sha(B/'actor_scale.py'),position_lr=")
    s=edit(s,'    position_lr.install(tr,out)','''    position_lr.install(tr,out)
    import staged
    assert Path(staged.__file__).resolve()==B/'staged.py'
    staged.install(tr,out)
    assert tr.native.densify._staged''')
    s=s.replace('Reinstall only the same B0 position schedule','Restore the low center LR and absolute-step capacity policy')
    out(B/'extend/child.py',tx(s))
    s=origin(K/'extend/driver.py')
    s=edit(s,"    assert cpu['sources']['actor_scale']","    assert cpu['sources']['staged']==sha(B/'staged.py')\n    assert cpu['sources']['actor_scale']")
    s=edit(s,"for name in ('position_lr.py','actor_scale.py')","for name in ('position_lr.py','actor_scale.py','staged.py')")
    s=edit(s,"B/'actor_scale.py',B/'frozen.json'","B/'actor_scale.py',B/'staged.py',B/'frozen.json'")
    s=edit(s,"        assert marker['scale_code']",f"""        assert marker['arm']=='{arm}' and marker['actor_knn']=={joint} and marker['staged_sha']==sha(B/'staged.py')
        assert marker['scale_code']""")
    if not joint:
        s=s.replace("BASE/'formal_R/actor_scale.json'", "BASE/'formal_R/init_applied.json'").replace('actor_scale_receipt=','initialization_receipt=')
        s=edit(s,"    assert init['code']==sha(B/'actor_scale.py') and init['only_scaling'] is True","    assert not (BASE/'formal_R/actor_scale.json').exists()")
        s=edit(s,"assert marker['scale_code']==init['code']","assert marker['scale_code']==sha(B/'actor_scale.py')")
    s=edit(s,"    return events\n\ndef free()", """    import sys
    sys.path.insert(0,str(B))
    import staged
    assert Path(staged.__file__).resolve()==B/'staged.py'
    rows=[json.loads(l) for l in (r/'capacity.jsonl').read_text().splitlines()]
    assert rows[0]['step']==m['first'] and rows[0]['before']==orig['dynamic_points']
    previous=rows[0]['before']
    for e in rows:
        assert e['cap']==staged.cap(e['step']) and e['before']==previous
        assert e['event']==staged.event_due(e['step'],previous)
        assert e['after']<=e['cap']
        if not e['event']:assert e['after']==previous
        previous=e['after']
    assert all(e['dynamic_points']<=staged.cap(e['step']) for e in events)
    assert previous==events[-1]['dynamic_points']
    if m['first']==5001 and m['last']>=5100:
        assert any(e['step']==5100 and e['event'] for e in rows)
    return events

def free()""")
    s=edit(s,"'lr.jsonl','lr_parent.json'","'capacity.jsonl','lr.jsonl','lr_parent.json'")
    out(B/'extend/driver.py',tx(s))
    s=origin(K/'screen10.py')
    s=s[:s.index("    if not (B/'tail_actor_L10.json')")]+"""    prior=B.parent/'s1_vehicle_knn_20261229/tail_actor_L10.json'
    m=read(prior)
    assert m['tag']=='L10' and m['status']=='PASS' and m['training_only'] and len(m['rows'])==6
    assert m['checkpoint']=='7e80f5a3cd871f4cf956935dd12a9ff15823a92913a45d2d53798558f70bbd98'
"""
    out(B/'screen10.py',tx(s))
    # tx rewrites the reference folder as well. Bind the immutable shared L10 record.
    v=K/'tail_actor_L10.json'
    assert sha(v)=='50d23c4b1f40bc2d63ed3c9ff6c912bdabedf298139995a1cf785c8622c7c0e4'
    anchor=B/v.name
    if not anchor.exists():anchor.symlink_to(v)
    assert anchor.samefile(v)
    out(B/'post10.sh',tx('\n'.join(l for l in origin(K/'post10.sh').splitlines() if 'usage.py' not in l and 'scale_trace.py' not in l)+'\n'))
    s=origin(K/'finish.py')
    s=s[:s.index("    usage=load(")]+"""    logs=['formal_R/steps.jsonl','formal_SH/steps.jsonl']
    def samples(path):
        for l in path.read_text().splitlines():
            v=json.loads(l)
            yield [v[k] for k in ('step','camera_name','raw','observation_id','pose_timestamp','time_shift')]
    def history(j,t):
        a=[i for p in logs for i in samples(j/t/'job'/p)]
        return a+list(samples(j/'scale_z/10000/run/steps.jsonl'))
    ours=history(J,'K05')
    assert len(ours)==10000 and ours==history(J.parent/'s1_vehicle_lr_20261228','L05')
    assert [row[0] for row in ours]==list(range(1,10001))
"""+s[s.index('    runs={}'): ]
    s=edit(s,"        assert load('scale_trace_'+str(cap['step']))[tag]['checkpoint']==cap['checkpoint']","""        tail=load('tail_actor_'+tag)
        assert tail['status']=='PASS' and tail['checkpoint']==cap['checkpoint'] and len(tail['rows'])==6""")
    s=edit(s,'hardware=f[\'hardware\'],archive_verified','matched_draws=len(ours),hardware=f[\'hardware\'],archive_verified')
    out(B/'finish.py',tx(s))
if __name__=='__main__':
    for k in prefix:extend(k)
