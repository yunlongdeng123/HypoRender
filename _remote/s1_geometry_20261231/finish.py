"""Refuse a GPU release unless both sets of edits are complete on this boot."""
import os,sys,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from build_runtime import J,PRIOR,read,sha,save
import handoff_cpu
def proof(q,boot):
    assert read(q/'plan.json')['hardware']['boot']==boot==Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    plan=read(HERE.parent/'s1_robust_20261230/edit_plan.json')
    keys={(r['actor'],v['raw'],v['camera']) for r in plan['requests'] for v in r['keys']}
    assert len(keys)==210
    result={}
    for name,job in [('S10',PRIOR),('G10',J)]:
        f=J/'editgeo'/name/'manifest.json'
        d=read(f)
        assert d['model']==name and d['step']==10000 and d['optimizer_updates']==0 and d['status']=='PASS'
        assert d['checkpoint']==read(job/'STOP_AT_10000.json')['checkpoint'] and d['code']==sha(HERE/'editgeo_export.py')
        assert d['source_manifest']==sha(job/'F10/manifest.json') and d['plan']==sha(HERE.parent/'s1_robust_20261230/edit_plan.json')
        assert len(d['rows'])==210 and {(r['actor'],r['raw'],r['camera']) for r in d['rows']}==keys
        assert all(set(r['ops'])=={'identity','left','right','delete'} and r['ops']['delete']['owner']==0 for r in d['rows'])
        result[name]=sha(f)
    return dict(boot=boot,manifests=result,queue=q.name,edits=1680,checkpoint=read(J/'STOP_AT_10000.json')['checkpoint'])
def main():
    q=J/sys.argv[1];boot=sys.argv[2]
    assert q.parent==J and q.resolve()==q and q.name[0]=='q' and q.name[1:].isdigit()
    file=q/'joint.json'
    if '--proof' in sys.argv:
        save(file,proof(q,boot))
        return 'COMPLETED'
    if not file.exists():
        if (q/'done.exit').exists() and read(q/'done.exit'):return 'FAILED'
        if (J/(q.name+'.exit')).exists() and read(J/(q.name+'.exit')):return 'EXTRA_EXPORT_FAILED'
        return 'WORKING'
    assert proof(q,boot)==read(file)
    return handoff_cpu.main()
if __name__=='__main__':print(main())
