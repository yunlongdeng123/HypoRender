"""Compare high and low normalized projection and check the actual view sampler."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import json
import torch
from views import HERE, view, project, similarity, psnr
from train import write, draw


def main():
    torch.set_num_threads(2)
    picks=[draw(i) for i in range(35001,40001)]
    assert set(picks)=={(n,c) for n in range(198) if n%5!=4 for c in range(3)}
    worst_mat=0.
    total=0
    expected=json.loads((HERE/'data.json').read_text())['samples']
    for i in range(198):
        for c in range(3):
            hi,lo=[view(i,c,low=flag,evaluation=True,device='cpu') for flag in (False,True)]
            assert hi['rgb'].shape==(3,640,960) and lo['rgb'].shape==(3,320,480)
            err=max(float((x-y).abs().max()) for x,y in zip(project(hi),project(lo)))
            worst_mat=max(worst_mat,err)
            assert torch.equal(hi['view'],lo['view']) and err<1e-5
            assert int((hi['mask']&hi['valid']).sum())==expected[i]['hits'][c]
            if i%5==4:
                try:
                    view(i,c,device='cpu')
                except ValueError as e:
                    assert 'Held-out' in str(e)
                else:
                    raise ValueError('Validation frame accessible for training')
            if i in (90,124,125,129):
                assert psnr(hi['rgb'],hi['rgb'],hi['valid'])>=99.99
                assert abs(similarity(hi['rgb'],hi['rgb'],hi['valid'])-1.)<1.e-5
            total+=1
    report=dict(verified=True,ndc_max_abs_error=worst_mat,checked_views=total,training_draws=len(picks),
                unique_training_views=len(set(picks)),validation_training_reads=sum(i%5==4 for i,_ in picks),
                holdout_training_calls_rejected=3*39,scope='Paired high/low camera matrices and sampling, CPU')
    write(HERE/'camera_audit.json', report)
    print(report)


if __name__=='__main__':
    main()
