"""Cross-check steps, initialization, charged work, archive and actual training hits."""
import json,sys,os,hashlib
from pathlib import Path
from launch import B,J,Z,ARMS,sha,read,save,base,topology
def main(tag):
    j=J/tag
    h=j/'job'
    assert int((j/'seal.cpu.exit').read_text())==0
    a=read(j/'archive.json');refs={}
    for k,p in a['files'].items():
        if 'data' in p:
            loc=J/k
            assert p['data']['sha256']==read(loc.with_suffix('.pt.json'))['sha256']
            assert loc.stat().st_size==p['data']['bytes']
            assert loc.is_symlink()==p['link']
            if p['link']:assert Path(p['data']['path'])==loc.resolve()
            refs[k]=dict(sha=p['data']['sha256'],bytes=p['data']['bytes'],uri=p['data']['path'])
    q=J/'test/job/passed.json'
    smoke=read(q)
    if tag=='test':
        assert a['stamp']==sha(q)==read(j/'coverage.json')['pass_sha']
        report=dict(checks=read(j/'coverage.json'),identity=smoke['binding']['identity'],
            cuda_s=smoke['cuda_s'],loss_abs=smoke['loss_max_abs'],restore=smoke['full_restore'],steps=smoke['replay_n'],
            transition=smoke['transition_step'],preview=smoke['preview']['views'],timing=read(h/'timing.json'),
            first_exit=int((J/'run1.exit').read_text()),log=sha(J/'run1.log'))
    else:
        proof=read(h/'complete.json')
        assert read(B/f'score/records/{tag}.json')['checkpoint']==proof['sha256']
        assert a['stamp']==sha(h/'complete.json') and proof['gate']==sha(q)
        assert proof['draws']==read(Z/'complete.json')['draws']
        assert proof['first']['seed']['before_parameters']==read(Z/'formal_R/init_applied.json')['before_parameters']
        assert proof['training_updates']==5000
        assert proof['sha256']==sha(h/'formal_SH/complete_005000.pt')
        assert int((j/'score.cpu.exit').read_text())==0
        seq=[];matches={}
        for stage in ('formal_R','formal_SH'):
            u=h/stage
            seq+=base.rows(u/'steps.jsonl')
            matches[stage]={k:sha(u/k)==sha(Z/stage/k) for k in ('training_confidence.pt','frozen_training_witnesses.pt','loaded_protocol.json')}
            assert all(matches[stage].values())
        assert topology(h/'formal_R')==read(h/'timeline.json')
        diffs=proof['comparison']['full']
        assert diffs['draw_differences']==0 and diffs['target_count_differences']==dict(road=0,surface=0)
        assert len(seq)==5000 and all(x['step']==i+1 for i,x in enumerate(seq))
        assert {(x['camera_name'],x['raw']) for x in seq}=={(c,i) for c in base.CAMS for i in range(199) if i%5!=4}
        metrics=read(J/'score'/tag/'manifest.json')
        assert metrics['views']==117 and metrics['checkpoint']==proof['sha256']
        report=dict(initialization=sha(h/'formal_R/init_applied.json'),same_draws=proof['draws'],frozen_matches=matches,
            weights=proof['sha256'],timeline=topology(h/'formal_R'),timing=read(h/'timing.json'),physical_capture_s=metrics['elapsed'],
            formal_updates=5000,restore=proof['second']['restored'],gate=proof['gate'],checkpoint=proof['checkpoint'],
            topology_record=proof['changes'],peak_mib=max(t['memory_peak_mib'] for t in seq),first_topology_delta=diffs['first_topology_count_difference'],targets=diffs['target_count_differences'])
    assert not list(h.glob('*/actor_scale.json'))
    from grid_audit import verify_grids
    grid=verify_grids(h,('test_R','replay','test_SH') if tag=='test' else ('formal_R','formal_SH'))
    assert grid==(read(j/'coverage.json')['grid'] if tag=='test' else proof['changes']['grid'])
    report.update(arm='B6-guarded',grid=grid,archive_manifest=sha(j/'archive.json'),states=refs,record=a['stamp'],evaluator=sha(__file__))
    save(B/f'records/{tag}.json',report)
    print(tag,report.get('frozen_matches'),len(refs))
if __name__=='__main__':
    for tag in sys.argv[1:]:main(tag)
