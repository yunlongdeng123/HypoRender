"""Seal completed remote-only states. Keep active runs and recoverable milestones on SSD."""
from launch import E,J,B,ARMS,read,save,sha,sys,base,B9
import shutil
sys.path.insert(0,str(B9))
import archive as a
a.J=J
a.disk=lambda:a.mount().parent/B.name
def seal(tag):
    assert tag in (*ARMS,'test')
    folder=J/tag/'job'
    smoke=tag=='test'
    stamp=folder/('passed.json' if smoke else 'complete.json')
    pin=sha(stamp)
    proofs={}
    if not smoke:
        assert read(stamp)['sha256']==read(J/'score'/tag/'manifest.json')['checkpoint']
        assert read(stamp)['gate']==sha(J/'test/job/passed.json')
    else:assert read(folder.parent/'coverage.json')['pass_sha']==pin
    for p in sorted(folder.rglob('*.pt')):
        if not p.with_suffix('.pt.json').is_file():continue
        # Only inactive, verified probes and intermediate rolling snapshots
        # switch to a verified cloud reference, never live rolling states.
        link=p.is_symlink() or (p.stat().st_nlink==1 and (smoke or p.parent.name=='rolling' or p.name=='restore_probe_complete.pt'))
        proofs[str(p.relative_to(J))]=a.archive(p,link)
        print('archived',p,flush=True)
    assert len(proofs)>3
    meta=a.disk()/'meta'/pin
    paths=[stamp,folder/'binding.json',J/'ready.json',B/'launch.py',B/'staged.py',B/'position_lr.py',B/'actor_scale.py',B/'design.json',B/'score/bridge.py',
           *[p for p in folder.glob('*/*') if p.name in (
          'finished.json','steps.jsonl','topology.jsonl','capacity.jsonl','lr.jsonl','confidence_receipt.json','intervention.json','restore.json','init_applied.json','actor_scale.json','local_sigma.npy','effective_protocol.json','transform.json')]]
    paths.extend([B/'grid_audit.py',*sorted(folder.glob('*/lineage/B6_*.npz'))])
    paths.extend([B/'growth.py',B/'observations.py',B/'observations.json'])
    paths.extend(folder.glob('*/growth_binding.json'))
    for name in ('early_rgb.py','lineage.py','prune_proxy.py'):
        rel='code/early/'+name
        proofs[rel]=a.put(E/name,meta/rel)
    if not smoke:paths.extend([folder/'timeline.json',J/'score'/tag/'manifest.json'])
    for p in paths:
        rel=('code/'+str(p.relative_to(B))) if p.is_relative_to(B) else str(p.relative_to(J))
        proofs[rel]=a.put(p,meta/rel)
    path=folder.parent/'archive.json'
    save(path,dict(stamp=pin,boot=a.boot(),files=proofs,free=shutil.disk_usage(J).free))
    print('ARCHIVE PASS',tag,sha(path))
if __name__=='__main__':seal(sys.argv[1])
