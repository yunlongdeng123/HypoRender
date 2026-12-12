"""Make a read-only input view for the refined a7 trial, preserving the first transfer trial."""
from pathlib import Path
import argparse,hashlib,json

def read(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def link(old,target):
    target.parent.mkdir(exist_ok=True,parents=True)
    if not target.is_symlink():
        assert not target.exists()
        target.symlink_to(old,target_is_directory=True)
    assert target.resolve()==old.resolve()
def select(first,second):
    assert first.parent==second.parent and first!=second
    base=first/'native/a7_delete/front/complete.json'
    refined=first/'choices/refined'
    visible=first/'choices/with_surface'
    a=read(refined/'complete.json')
    b=read(visible/'complete.json')
    assert a['native_sha256']==b['native_sha256']==sha(base)
    assert b['source_sha256']==sha(refined/'complete.json')
    assert b['audit_sha256']==sha(visible/'audit.json') and b['mode']=='symmetric'
    assert a['summary']['opaque_changes']==a['summary']['outside_support_changes']==0
    assert len(b['rows'])==len(a['rows'])==199 and b['case']=='a7_delete'
    assert all(i==r['raw'] and sha(r['path'])==r['sha256'] for i,r in enumerate(b['rows']))
    assert a['checkpoint']==b['checkpoint']==read(first/'gate.json')['checkpoint']
    for name in ('native','gate.json','movement_audit.json','qprobe'):
        link(first/name,second/name)
    for branch in ('a9_speed','ego_right_1'):
        for top in ('recam','outputs'):
            link(first/top/branch,second/top/branch)
    link(visible,second/'outputs/a7_delete/candidate/front')
    proof=dict(checkpoint=a['checkpoint'],raw_sha=sha(base),refined=sha(refined/'complete.json'),
               selected=sha(visible/'complete.json'),smoke_gate=sha(first/'gate.json'),
               anchor_raws=a['anchor_raws'],road=a['summary'],surface=read(visible/'audit.json')['totals'],
               first=read(first/'outputs/a7_delete/candidate/front/complete.json')['summary'],
               right_diagnostic=read(first/'crosscheck/front_right/complete.json')['summary'])
    path=second/'selected.json'
    if not path.exists():path.write_text(json.dumps(proof,indent=1,allow_nan=False))
    assert read(path)==proof
    print('selected',proof['selected'],proof['anchor_raws'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('first',type=Path)
    p.add_argument('second',type=Path)
    args=p.parse_args()
    select(args.first.resolve(),args.second.resolve())
