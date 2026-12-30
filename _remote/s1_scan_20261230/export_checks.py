"""Small reproducible ledger for paired identity, shadow and gray-support checks."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from build_runtime import *
def ledger():
    tab={}
    for tag in ['I10','S10']:
        p=J/'edits'/tag/'manifest.json'
        raw=read(p)['rows']
        assert len(raw)==210 and sha(p)==read(HERE/'review.json')['edits'][tag]['manifest']
        item=tab[tag]=dict(manifest=sha(p),count=len(raw),replay_peak=max(x['replay']['maximum'] for x in raw),
         source_channel_clear=sum(not x['metrics']['delete']['owner_mass'] for x in raw))
        for mode in ['identity','left','right']:
            z=[r['metrics'][mode]['shadow'] for r in raw]
            item[mode]=dict(peak_darkening_8bit=255*max(k['peak'] for k in z),views_with_any_darkening=sum(k['peak']>0 for k in z),
                     pixels_at_least_one_level=sum(k['pixels_ge_1_255'] for k in z),
                     views_at_least_one_level=sum(k['pixels_ge_1_255']>0 for k in z),
                     max_alpha_drift=max(k['alpha_max_delta'] for k in z))
    return dict(script=sha(Path(__file__)),scope='all 210 interventions including unsupported cameras',models=tab)
if __name__=='__main__':
    report=ledger()
    path=HERE/'export_checks.json'
    if sys.argv[1:]==['--write']:save(path,report)
    assert read(path)==report
    print(sha(path))
