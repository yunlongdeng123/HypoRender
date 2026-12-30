#!/usr/bin/python3 -ISB
"""Read-only audit of historical vehicle archives. No deserialization of models.
Cloud checkpoint payloads are checked by path and size against archived JSON
whose digest is recomputed. This is not a new 49 GB checkpoint rehash.
"""
import sys,stat,json,os,collections,time
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
import retire_scan as t
SELF=Path(__file__).resolve()
OUT=t.HERE/'retire_history.json'
def verify(p,r,kind):
    q=Path(r['path'])
    assert q.is_relative_to(t.BASE/p.name) and '..' not in q.parts
    assert len(r['sha256'])==64 and r['bytes']>0
    st=q.lstat()
    assert stat.S_ISREG(st.st_mode) and st.st_size==r['bytes']
    if kind=='data':
        assert q.suffix=='.pt' and r['sha256'] in q.parts
    elif kind=='meta':
        assert r['bytes']<=1_000_000
        v=q.read_bytes()
        assert t.digest(v)==r['sha256']
        return json.loads(v)
    else:
        assert kind=='support' and r['bytes']<=25_000_000
        assert t.sha(q)==r['sha256']
def run():
    t.mount()
    assert not OUT.exists()
    start=t.stamp()
    records={}
    files=[]
    errors=[]
    for p in sorted(t.W.glob('s1_vehicle*')):
        if not p.is_dir() or p.is_symlink():continue
        for pat in ('*/archive.json','*/*/archive.json','*/*/*/archive.json'):
            for a in sorted(p.glob(pat)):
                assert a.resolve(strict=True)==a
                o=t.read(a)
                rel=str(a.relative_to(t.W))
                records[rel]=dict(sha256=t.sha(a),states=0,auxiliary=0,state_bytes=0,other_bytes=0)
                for k,r in o['files'].items():
                    files.append((p,rel,k,r))
    assert len(records)==25 and len(files)==1118
    n=0
    for groups in (True,False):
        for p,rel,k,r in files:
            if ('data' in r)!=groups:continue
            for attempt in range(2):
                try:
                    a=records[rel]
                    if groups:
                        assert r['meta']['path']==r['data']['path']+'.json'
                        verify(p,r['data'],'data')
                        m=verify(p,r['meta'],'meta')
                        assert m['sha256']==r['data']['sha256'] and m['bytes']==r['data']['bytes']
                        assert m['step']==r['step']
                        a['states']+=1
                        a['state_bytes']+=r['data']['bytes']
                        a['other_bytes']+=r['meta']['bytes']
                    else:
                        verify(p,r,'support')
                        a['auxiliary']+=1
                        a['other_bytes']+=r['bytes']
                    break
                except (AssertionError,OSError,KeyError,ValueError) as ex:
                    if attempt==0:
                        time.sleep(.1)
                        continue
                    errors.append([rel,k,type(ex).__name__])
                    if len(errors)<=3:print('MISMATCH',errors[-1],flush=True)
            n+=1
            if n%100==0 or n in (147,len(files)):print('CHECKED',n,len(errors),t.free(),flush=True)
    totals={k:sum(e[k] for e in records.values()) for k in ['states','state_bytes','auxiliary','other_bytes']}
    result=dict(status='CHECKED' if not errors else 'REVIEW',tool=t.sha(SELF),
        start=start,end=t.stamp(),source_root=str(t.W),cloud=str(t.BASE),
        scope='Existing archive.json under s1_vehicle* up to three levels of child folders. Checkpoint paths and sizes only, SHA-256 recomputed for each matching JSON and all auxiliary files. No old checkpoint payload read.',
        totals=totals,manifests=records,errors=errors)
    print('RESULT',totals,len(errors),flush=True)
    t.save(OUT,result)
if __name__=='__main__':run()
