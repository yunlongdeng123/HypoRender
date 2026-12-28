"""Replay the preselection in RAM. Only a fresh CPU verification receipt is written."""
from prepare import *
def verify(label):
    out=checked_label(label);manifest=read(out/'manifest.json')
    check=Path(manifest['prefix']);r=Path(manifest['runtime'])
    assert contract()==manifest['source_hashes'] and sha(out/'mask.npz')==manifest['mask_sha']
    state=checkpoint(check,2000,'R',r)
    assert state['digest']==manifest['prefix_sha']
    active=identity(r)
    flags=road_flags(r,active)
    table,counts,roots=scan_candidates(state,active,flags,r)
    assert counts==manifest['counts'] and roots==read(out/'roots.json')
    with np.load(out/'mask.npz',allow_pickle=False) as f:
        assert set(f.files)==set(table)
        for k,v in table.items():
            assert f[k].dtype==v.dtype and f[k].shape==v.shape and digest(f[k])==digest(v),k
    result=dict(script=sha(__file__),status='CPU_MASK_REPLAY_BITWISE_EQUAL',uid_count=len(table['uid']),
        label=label,mask=manifest['mask_sha'],fields=sorted(table.keys()),checkpoint=state['digest'],
        selection_script=sha(HERE/'prepare.py'),manifest=sha(out/'manifest.json'))
    save(out/'verified.json',result)
    print(result,flush=True)
if __name__=='__main__':
    assert len(sys.argv)==2
    verify(sys.argv[1])
