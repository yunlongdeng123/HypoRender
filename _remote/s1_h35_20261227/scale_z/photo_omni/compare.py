"""Join two precomputed score tables. No inference or training.
From $B9 use /root/autodl-tmp/envs/hyporender-cpu/bin/python -Bu scale_z/photo_omni/compare.py 35000
"""
from shared import *
import argparse
PIN='59548a220f54e18474ee0b447b2578516d7fc026ad4072fdd16e644b8ef38566'
def run(step):
    assert sha(REF)==PIN
    ref=read(REF)
    assert ref['status']=='PASS' and ref['manifest']==sha(OMNI/'complete.json')
    assert ref['helper']==sha(HERE/'shared.py') and ref['source']==sha(HERE/'reference.py')
    assert ref['checkpoint']==omni['checkpoint'] and ref['trained_on_all_597']
    assert ref['legacy']==sha(z.EVAL/'photo.py') and ref['resolution']==[960,640]
    assert ref['regression']['photo']==PINS[Z/'records/photo_15000.json']
    root,manifest,prod,proof=stage(step)
    assert ref['weights']==prod['weights']
    baseline=by_id(ref['views'])
    label=f'Z{step//1000:02}'
    order=[label,'OmniRe40K']
    rows=[]
    for trial in prod['views']:
        i,c=key(trial)
        om=baseline[i,c]
        assert all(trial[k]==om[k] for k in ['pixels','support','reference_edge','reference_hf','edge_px','border_px'])
        item=dict(raw=i,camera=c)
        for k in METRICS:
            item[k]=[trial[k][1],om[k]]
            assert all(map(math.isfinite,item[k]))
        rows.append(item)
    summary={};difference={};wins={}
    for c in GROUPS:
        group=[r for r in rows if c in ('all',r['camera'])]
        assert len(group)==(117 if c=='all' else 39)
        summary[c]={};difference[c]={};wins[c]={}
        for k in METRICS:
            values=np.array([r[k] for r in group])
            score=[prod['summary'][c][k][1],ref['summary'][c][k]]
            assert np.allclose(values.mean(0),score,atol=1.e-12,rtol=0)
            delta=values[:,0]-values[:,1]
            assert abs(delta.mean()-(score[0]-score[1]))<1.e-12
            summary[c][k]=score
            difference[c][k]=float(delta.mean())
            wins[c][k]=int(((delta<0) if k=='lpips' else (delta>0)).sum())
    out=dict(status='PASS',step=step,source=sha(__file__),helper=sha(HERE/'shared.py'),order=order,
        inputs=dict(z_photo=proof,z_manifest=prod['manifest'],omni_photo=PIN,omni_manifest=ref['manifest'],
            reference_z15=ref['regression']['photo'],photo_kernel=ref['legacy'],rgb_manifest=PINS[RGB/'manifest.json']),
        checkpoints=[manifest['checkpoint'],omni['checkpoint']],resolution=[960,640],times=z.HELD,views=117,
        trained_on_eval_views=[False,True],training_view_counts=[480,597],summary=summary,
        z_minus_omni=difference,better_views_z=wins,rows=rows,
        notes=['Same physical three-camera targets. Equal weight per image. Higher PSNR and SSIM-Y are better, lower LPIPS is better.',
            'Z uses the frozen H15 image correction fitted on the 160 training times. OmniRe uses native RGB. OmniRe fitted all 597 views, including these 117 S1 held-out views. This evaluates image fidelity on common inputs and does not establish equal-protocol generalisation.',
            'Z pose follows the world-height adjustment. OmniRe uses its original exposure poses and native raw/198 object clock.'])
    dst=HERE/f'compare_{step}.json'
    save(dst,out)
    print('PASS',order,summary,'z_minus_omni',difference,sha(dst),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('step',type=int,choices=z.FORMAL)
    run(p.parse_args().step)

