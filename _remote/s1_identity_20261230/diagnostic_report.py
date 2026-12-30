"""Render the no-GPU review from verified receipts. Keep the image panels outside Git."""
from pathlib import Path
import sys,os,json,html
sys.path.insert(0,str(Path(__file__).resolve().parent))
from build_runtime import J,read,sha,HERE,save
Q=J/'score'
def load():
    paired=read(Q/'paired.json')
    review=read(Q/'review10.json');tracks=read(Q/'tracks.json')
    meta=read(Q/'panels/manifest.json');images=meta['rows']
    decision=read(HERE/'diagnosis.json')
    assert review['state']['checkpoint']==paired['evidence']['I10']['checkpoint']==tracks['checkpoint']
    assert tracks['review']==sha(Q/'review10.json')==decision['review']
    assert decision['panels']==sha(Q/'panels/manifest.json') and decision['tracks']==sha(Q/'tracks.json')
    assert decision['checkpoint']==tracks['checkpoint'] and decision['status'] in ('HOLD','RELEASE')
    if decision['status']=='RELEASE':
        assert review['status']=='NUMERICAL_PASS' and not review['problems']
    assert all(sha(Q/'panels'/r['file'])==r['sha256'] for r in images)
    assert len(images)==19 and sum(r['kind']=='deletion' for r in images)==16
    bg=read(HERE/'background_gate.json')
    extra=read(Q/'extra/cases.json')
    assert extra['review']==tracks['review'] and decision['paired_views']==sha(Q/'extra/cases.json')
    assert decision['background']==sha(HERE/'background_gate.json') and bg['checkpoint']==decision['checkpoint']
    if bg['status']=='BLOCK' or review['problems']:assert decision['status']=='HOLD'
    assert all(sha(Q/'extra'/r['file'])==r['sha256'] for r in extra['rows'])
    images=images+extra['rows']
    proofs={k:sha(Q/k) for k in ('paired.json','uncertainty.json','review10.json','panels/manifest.json','tracks.json')}
    d=read(HERE/'mask_quality.json')['grids']['train']
    cleanup=[read(HERE/k) for k in ('retire_released.json','retire_caches.json')]
    compact=dict(background=bg,status=decision['status'],checkpoint=tracks['checkpoint'],state=review['state'],
       models={k:{group:dict(whole=row['whole'],equal=row['main']['equal_actors'],
                   n=row['main']['n'],by_actor=row['main']['by_actor']) for group,row in v.items()}
               for k,v in paired['models'].items()},
       paired=review['score']['paired'],per_actor={a:{k:v[k] for k in ('delta_target','p95_target','p95_core','delta_core','worst')} for a,v in review['score']['actors'].items()},
       problems=review['problems'],flags=review['flags'],attribution=review['attribution'],weak=tracks['warnings'],
       proofs=proofs,decision=decision,training_label=dict(old=d['history']['visible'],new=d['visible_totals'],old_fp=d['history']['core']['fp'],new_fp=d['core_totals']['fp']),
       cleanup=dict(freed=sum(x['observed_change'] for x in cleanup),restore_sha256=cleanup[0]['restore_sha256']))
    return compact,dict(tracks=tracks['actors'],panels=[{k:r[k] for k in ('actor','camera','raw','file','kind','layout')} for r in images])
def main():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
    compact,more=load()
    data=json.dumps(dict(compact,**more),ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
    template=(HERE/'diagnostic_template.html').read_text()
    assert template.count('%DATA%')==1
    out=template.replace('%DATA%',data)
    decision=compact['decision']
    if decision['status']=='HOLD':
        assert (J/'PAUSE_AFTER_STAGE').exists() and not (J/'fit1/15000').exists()
        save(J/'REVIEW_HOLD.json',dict(decision=sha(HERE/'diagnosis.json'),step=10000,checkpoint=compact['checkpoint'],
             problems=compact['problems'],background=decision['background'],training_permitted=False))
    (Q/'index.html').write_text(out)
    save(Q/'diagnostic10.json',compact)
    print('HTML',len(out),sha(Q/'index.html'),sha(Q/'diagnostic10.json'))
if __name__=='__main__':main()
