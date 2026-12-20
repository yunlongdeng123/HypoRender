"""Matched native evaluations. Count overlapping four-frame and clip observations once."""
from worker import E,H,F,read,Path,write,sha
import json
import statistics

def metrics(root,stages):
    out={}
    for stage in stages:
        file=root/('review_'+stage)/'metrics.json'
        if not file.exists():file=next(root.glob('inspect_*/review_'+stage+'/metrics.json'))
        doc=read(file)
        assert doc['engineering_ok']
        for row in doc['rows']:
            key=(row['raw'],row['camera'])
            if key in out:assert out[key]==row
            out[key]=row
    return out

def run():
    p=read(H/'formal.json')
    root=Path(p['cold_evaluation'])
    stages=['four','holdout','edge','edge_val','a27','sequence']
    a,b=metrics(F/'sh_5k',stages),metrics(root,stages)
    assert a.keys()==b.keys()
    stats=dict(observations=len(a),unique_raw=len({k[0] for k in a}),step=p['formal_updates'],
        new_checkpoint=p['sha256'],parent=p['initial'],peak_mib=p['peak_reserved_mib'],person_updates=p['person_updates'],
        max_restore=max(r['restore_max'] for r in b.values()),max_deleted_owner=max(r['delete']['owner_max'] for r in b.values()),
        failures=sum(bool(r['failures']) for r in b.values()),units='RGB MAE in projected regions, 8 bit, unweighted observations',
        groups={})
    for actor in ['ped31','a9','a3','a10','a27']:
        for split in ('all','holdout','train'):
            def get(r):return r['person'] if actor=='ped31' else r['vehicles'].get(actor,{})
            pairs=[]
            for key in a:
                if split!='all' and (key[0]%5==4)!=(split=='holdout'):continue
                old,new=get(a[key]),get(b[key])
                if old.get('mae') is None or new.get('mae') is None:continue
                assert old['pixels']==new['pixels'] and old['before_mae']==new['before_mae']
                pairs.append([new['before_mae'],old['mae'],new['mae']])
            if not pairs:continue
            avg=[round(statistics.mean(t),5) for t in zip(*pairs)]
            stats['groups'][actor+'/'+split]=dict(n=len(pairs),old35=avg[0],articulated5=avg[1],articulated35=avg[2],
                improved_vs_5k=sum(x[2]<x[1] for x in pairs))
    write(E/'checks/native_metrics.json',stats)
    print(json.dumps(stats,indent=1))
if __name__=='__main__':run()
