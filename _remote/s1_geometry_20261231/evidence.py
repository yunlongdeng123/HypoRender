"""Assemble only lightweight receipts and cross-check all stage interfaces."""
import os,sys,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from build_runtime import read,put,save,sha,J,space
paths=['score/summary','rolling/post_pose','rolling/rolling_test','cover/cover_test',
       'editgeo/paired','editgeo/composition','refine/refine_audit','refine/refine_ledger',
       'examples/samples','data_verified','attribution/attribution_panel']
links={k.split('/')[-1]:k for k in paths}
links.update(cohort_summary='cohort/summary',cohort_overlap='cohort/overlap',
             attribution_summary='attribution/summary')
local=['review','score_test','road_result','edit_readout','color_eval','spatial_eval']
def main():
    space()
    assert sys.argv[1:] in (['--verify'],['--assemble'])
    for name,path in links.items():
        p=J/(path+'.json');dest=HERE/(name+'.json')
        assert p.stat().st_size<500000 and dest.resolve()==dest
        if '--assemble' in sys.argv:put(dest,p.read_bytes())
        assert sha(p)==sha(dest)
    files={n+'.json':sha(HERE/(n+'.json')) for n in list(links)+local}
    stop=read(J/'STOP_AT_10000.json')
    assert stop['step']==10000 and (J/'PAUSE_AFTER_STAGE').is_file()
    q=read(J/'q31/joint.json')
    assert q['edits']==1680 and q['checkpoint']==stop['checkpoint']
    for name in ['S10','G10']:assert q['manifests'][name]==sha(J/'editgeo'/name/'manifest.json')
    assert files['summary.json']=='61807ca92086d523928c1e0e030141657b50b6b22a3bdbf2bac0e1d3d4714b7f'
    checks=read(HERE/'review.json')
    assert not checks['release'] and not checks['continuation']
    t=checks['training']
    assert t['completed_10k'] and not t['completed_25k'] and t['updates_after_export']==0
    assert t['input_schedule_matches_control'] and t['formal']['stages']['10000']['checkpoint_sha256']==stop['checkpoint']
    assert sha(Path(stop['fit'])/'10000/complete_010000.pt')==stop['checkpoint']
    shots=read(HERE/'samples.json')['rows']
    assert len(shots)==12
    for row in shots:assert sha(J/'examples'/row['file'])==row['sha256']
    assert sha(J/'attribution/attribution_panel.webp')==read(HERE/'attribution_panel.json')['sha256']
    h=read(HERE/'attribution_summary.json')
    assert h['checks']['paired_scores']==6237 and h['checks']['max_official_error']<2e-6
    cohort=read(HERE/'cohort_summary.json')
    assert cohort['subsets']['fast']['n']==555
    keys={(r['actor'],r['raw']):r for r in h['left_only_rows']}
    assert len(keys)==75 and abs(sum(v['gap'] for v in keys.values())-cohort['share']['G10']['part'])<2e-6
    for name in ['color_eval','spatial_eval']:
        report=read(HERE/(name+'.json'))
        assert report['source']==sha(HERE/(name+'.py')) and report['max_error']<2e-6
        rows=[v for v in report['observations'] if v.get('group','left_only')=='left_only']
        assert len(rows)==75 and {(v['actor'],v['raw']) for v in rows}==set(keys)
        for v in rows:
            g,s,o=keys[v['actor'],v['raw']]['score']
            assert abs(g-v['lp'][0])<2e-6 and abs(o-v['lp'][-1])<2e-6
    ledger=read(HERE/'refine_ledger.json')['G10']
    assert ledger['final_rows']==t['counts']['dynamic_points'] and ledger['checkpoint']==stop['checkpoint']
    out=HERE/'evidence.json'
    if '--verify' in sys.argv:assert out.exists()
    save(out,dict(files=files,checkpoint=stop['checkpoint'],joint=sha(J/'q31/joint.json'),
        training_steps=10000,continuation=False,inputs=sha(J/'bound.json'),status='COMPLETE_DIAGNOSTIC'))
    print('PASS',sha(out),len(files))
if __name__=='__main__':main()
