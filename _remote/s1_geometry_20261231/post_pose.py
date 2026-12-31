"""Read-only 10K centre projections before/after enabling per-Gaussian readout.
CPU usage: $P -IBu post_pose.py --control, then --write after training or --verify.
All checkpoints, pose fields and images stay remote. No torch.load or optimizer steps.
"""
import sys,os,shutil,json
from pathlib import Path
from types import FunctionType
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import rolling_test as test
from rolling_test import np,torch,sha,read,W,S,OUT
import trajectory as tr
CTRL=HERE.parent/'s1_scan_20261230'
CONTROL=read(CTRL/'motion_effect.json')
ROOT=W/HERE.name
dest=OUT/'post_pose.json'
assert tr.sha(CTRL/'motion_effect.json')=='866f59fdb993ae5e743353109226a990d4bbf15eea02e7262c913e6d3a21a7f0'
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''


def model(name):
    root=S.parent if name=='S10' else ROOT
    assert min(shutil.disk_usage(p).free for p in ('/',root))>10**10
    stop=read(root/'STOP_AT_10000.json')
    fit=Path(stop['fit'])
    assert fit.resolve()==fit and fit.parent==root
    path=fit/'10000/complete_010000.pt'
    receipt=read(path.with_suffix('.pt.json'))
    assert receipt['status']=='COMPLETE_STATE_SAVED' and receipt['method']=='SH'
    assert receipt['bytes']==path.stat().st_size and receipt['step']==stop['step']==10000
    assert receipt['sha256']==stop['checkpoint']==read(root/'F10/manifest.json')['checkpoint']==tr.sha(path)
    assert stop['hardware']['pins']==tr.sha(root/'bound.json')
    runtime=root/'runtime'
    for k in ['config_C.json','base_code/editable_models.py','base_code/scan_inputs.json','views.json','inputs/transform_matrix.txt','inputs/s1_dz.json']:
        assert tr.sha(runtime/k)==tr.sha(S/k),k
    decode=FunctionType(tr.decode.__code__,dict(tr.decode.__globals__,R=runtime))
    state=decode(path)
    b,m,hashes=test.load()
    if name=='G10':
        for k,h in hashes.items():assert tr.sha(runtime/k)==h,k
    with torch.no_grad():
        for k in ['base_positions','base_quaternions','available','half_dims','reliable_body']:
            live=getattr(b.bank,k)
            if k=='base_quaternions':
                # CPU scipy and the training environment can round polar projections
                # of near-orthogonal float64 labels differently. Use the saved tensor.
                np.testing.assert_allclose(live.numpy(),state[k],atol=2.e-6,rtol=0.)
                live.copy_(torch.tensor(state[k]))
            assert np.array_equal(live.numpy(),state[k]),k
        assert np.isfinite(state['residual']).all() and state['residual'].shape==(199,16,6)
        b.bank.residual.copy_(torch.tensor(state['residual']))
        b.bank.enabled_residual=True
    meta=dict(checkpoint=receipt['sha256'],residual_sha256=sha(state['residual'].tobytes()),
              runtime=tr.sha(runtime/'base_code/editable_models.py'),updates=int(state['n_updates']))
    assert meta['updates']==10000-b.bank.args.editable_freeze_pose_until
    if name=='S10':assert meta==CONTROL['models']['S10']
    stats=test.synced(b,m)
    assert stats.pop('views')==597
    for group,d in stats.items():
        # "approximation" in the pre-training test uses the initial weight-free
        # exact trajectory. It is no longer an approximation error after fitting.
        del d['approximation']
        if name=='S10':
            ref=CONTROL['actors']['a3'] if group=='a3' else CONTROL['paired'][group]['all']
            assert d['mid']['n']==ref['n']
            for k,x in ref['pixel_960']['error']['S10_trained'].items():
                assert abs(x-d['mid'][k])<.002,(group,k,x,d['mid'][k])
    print(name,[(g,*(round(d[k]['p50'],6) for k in ['mid','rolling'])) for g,d in stats.items()],flush=True)
    return dict(meta=meta,groups=stats)


def main(mode):
    assert mode in ['--control','--write','--verify']
    s=model('S10')
    if mode=='--control':return
    g=model('G10')
    for group,d in g['groups'].items():
        assert all(v['n']==s['groups'][group][k]['n'] for k,v in d.items())
    data=dict(S10=s,G10=g,script=tr.sha(Path(__file__)),solver=tr.sha(HERE/'rolling_test.py'),
        calendar=tr.sha(OUT/'rolling.json'),before=tr.sha(OUT/'rolling_test.json'),
        definition='Projected trained actor centers against synced labels. Same 1929 observations at physical 960, and same 542 >=4m/s. S10.mid and G10.rolling are deployed. S10.rolling and G10.mid swap only projection at inference. Native is a separate unrectified front-only readout diagnostic, not the S10 native training path. No editing or RGB scoring.')
    buf=(json.dumps(data,sort_keys=True,allow_nan=False,indent=2)+'\n').encode()
    if mode=='--verify' or dest.exists():assert dest.read_bytes()==buf
    else:
        with dest.open('xb') as h:h.write(buf)
    print('POST_POSE_PASS',sha(buf),flush=True)


if __name__=='__main__':main(*sys.argv[1:])
