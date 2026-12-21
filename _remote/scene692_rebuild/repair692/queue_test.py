"""Isolated CPU tests. Exercise the real orchestration and denial paths with no external processes."""
import contextlib
import json
import tempfile
from pathlib import Path
from unittest.mock import patch
import queue692 as q

REAL=q.HERE


def case(plan,verdict,tamper=False):
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        calls=[]
        events=[]
        def step(engine,mode,limit,fd=None):
            calls.append((engine,mode))
            if engine=='accept':
                result={k+'_manifest_sha256':q.sha(tmp/k/'manifest.json') for k in ('native','qwen','recam')}
                q.write(tmp/'metrics.json',{})
                q.write(tmp/'acceptance.json',dict(**result,passed=verdict,failed=[] if verdict else ['quality'],
                    checks={str(i):bool(verdict or i) for i in range(10)},thresholds=plan['conditions'],
                    script=q.sha(tmp/'accept692.py'),metrics_sha256=q.sha(tmp/'metrics.json')))
                if tamper:q.write(tmp/'recam/manifest.json',{'tampered':True})
            if engine=='drive' and mode=='formal':
                q.write(tmp/'drive/summary.json',{})
            return 'dry run'
        q.write(tmp/'plan692.json',plan)
        for k in ('native','qwen','recam'):q.write(tmp/k/'manifest.json',{'test':k})
        (tmp/'accept692.py').write_bytes(b'')
        def journal(phase,**extra):
            events.append(phase)
        def valid(name):return (name,'formal') in calls
        outer=dict(HERE=tmp,PLAN=tmp/'plan692.json',stamp=journal,freeze=lambda:plan,execute=step,valid_outputs=valid,
                   archive=lambda group:group,lease=lambda x:contextlib.nullcontext(10),active=lambda:dict(
                       apps=[],controllers=[],free_mib=24000))
        with patch.multiple(q,**outer):
            try:
                q.run()
            except AssertionError:
                if not tamper:raise
                assert not any(c[0]=='drive' for c in calls)
                return 'changed ReCam receipt denied'
        assert not tamper
        expected=[(g,m) for g,m,t in q.JOBS if g!='drive' or verdict]
        assert calls==expected and events[-1]==('complete' if verdict else 'quality_rejected')
        return dict(passed=verdict,events=calls,final_state=events[-1])


if __name__=='__main__':
    plan=q.freeze()
    assert plan==q.read(q.PLAN)
    tests=[case(plan,False),case(plan,True),case(plan,True,True)]
    assert not q.available(dict(apps=['23'],controllers=[],free_mib=24564))
    assert not q.available(dict(apps=[],controllers=['99'],free_mib=24564))
    record=dict(test='CPU scheduler control flow only',verified=True,plan=q.sha(q.PLAN),tests=tests,gpu_calls=0)
    q.write(REAL/'queue_test.json',record)
    print(record)
