"""Summarize frozen inputs and mask recall, with labels isolated from the generation path."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cold import D, HOME, read, dump, sha
out={}
for model,stage,prior in [('F25','inputs','s1_finish25_20270101'),('V10','controls','s1_vis10_20270101')]:
    pair=HOME.parent/prior/'pair.json'
    prior_results=read(pair)
    old=prior_results['totals']['delete']['counts']
    measures=['views','referenced','tested','large','large_hit','flat_gray','flat_gray_hit','accurate_hit']
    totals={k:old[k] for k in measures}
    assert totals['referenced']==27553
    manifest=D/stage/'manifest.json'
    assert read(manifest)['model']==model
    groups=[]
    for result in read(D/stage/'baseline.json'):
        assert result['identity_test'] and result['manifest']==sha(manifest)
        group={k:result[k] for k in ['actor','camera','id','op']}
        group['frames']=[r['raw'] for r in result['frames']]
        group['mask_pixels']=result['counts']['pixels']
        group['mask_mae_before']=result['masked_mae']['raw']
        group['all_mae_before']=result['all_mae']['raw']
        matching=[r['counts'] for r in prior_results['rows'] if r['raw'] in group['frames']
                  and all(r[k]==group[k] for k in ('actor','camera','op'))]
        assert len(matching)==len(group['frames'])
        group['rays']={k:sum(x[k] for x in matching) for k in measures}
        assert group['rays']['tested']==result['counts']['tested']
        groups.append(group)
    out[model]=dict(pairs=sha(pair),inputs=sha(manifest),delete=totals,cases=groups)
dump(HOME/'cases.json',out)
print({k:v['delete'] for k,v in out.items()})
