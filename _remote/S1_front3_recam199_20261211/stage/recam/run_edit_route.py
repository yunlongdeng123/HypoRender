"""CPU-check all edited inputs, test their native model entry, then run 2 formal windows."""
from common import CHECKPOINT_SHA,ENV_PYTHON,ROOT,now,read,run_checked,sha,write
from import_edit import import_edit
from run_window import verify_result


def main():
    qwen = ROOT.parent/'qwen'
    audit_path = qwen/'input_audit_35k_final.json'
    if not audit_path.exists():
        run_checked(['/root/autodl-tmp/envs/qwen-image21/bin/python', '-Bu',
                     qwen/'audit_35k_inputs.py', '--complete'])
    audit = read(audit_path)
    assert audit['status']=='PASSED' and audit['checkpoint_sha256']==CHECKPOINT_SHA
    assert audit['audited_frames']==audit['verified_composites']==199
    assert audit['reproduced_current_inputs']==audit['verified_model_calls']==398
    assert audit['source_manifest_sha256']==sha(qwen/'run/manifest.json')
    import_edit()
    gate=read(ROOT/'checks/smoke_passed.json')
    assert gate['status']=='PASSED' and gate['real_cuda_sampling_seconds']>=600
    pair=ROOT/'pairs/delete_a9_qwen/CAM_FRONT/w000_120.json'
    output=ROOT/'engineering/edit_w000_120_next_stage_1'
    run_checked([ENV_PYTHON,ROOT/'run_window.py',pair,output,'--steps','1','--phase','engineering'])
    proof=verify_result(output)
    assert proof['identity']['route']=='delete_a9_qwen'
    write(ROOT/'checks/edit_gpu_entry_passed.json',dict(status='PASSED',
        entry_receipt_sha256=sha(output/'complete.json'),pair_sha256=sha(pair),
        qwen_35k_input_audit_sha256=sha(audit_path),
        formal_steps_unchanged=50,engineering_steps_separate=True,
        real_cuda_sampling_seconds=proof['real_cuda_sampling_seconds'],created=now()))
    run_checked([ENV_PYTHON,ROOT/'run_route.py','delete_a9_qwen','--camera','CAM_FRONT'])


if __name__=='__main__':main()
