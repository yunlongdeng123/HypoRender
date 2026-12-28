"""Read-only diagnostics. Recompute 54 pairs, inspect 51 fixed beams, then the 106 camera observations."""
import sys,os,subprocess,collections
from pathlib import Path
D=Path(__file__).resolve().parent
B=D.parent
sys.path.insert(0,str(B))
from archive import J,read,save,sha
P='/root/autodl-tmp/envs/hyporender-cpu/bin/python'
def pairs(stage,tag,base):
    import cases as c
    ref=read((B/'eval' if tag=='20000' else D/'views')/'records'/f'metrics_{stage}.json')
    info=read(base/'manifest.json')
    data={r['name']:r for r in ref['rows']}
    assert ref['manifest']==sha(base/'manifest.json')
    rows=[c.measure(tag,r,base,info) for r in c.prior['rows']]
    assert len(rows)==54 and len(data)==127 and sum(q['usable']>=30 for q in rows)==48
    for r in rows:
        z=data[r['name']]['px']
        assert r['px']==(z[2] if z else None)
    result=dict(source=sha(__file__),tag=tag,checkpoint=info['checkpoint'],rows=rows,
       rejects=dict(collections.Counter(k for r in rows for k in r['reject'])),
       valid=sum(r['px'] is not None for r in rows),under2=sum(r['px'] is not None and r['px']<=2 for r in rows))
    if tag=='20000':
        assert read(B/'cases/20000.json')['rows']==result['rows']
    else:
        save(B/'cases'/(tag+'.json'),dict(result,measure=sha(c.__file__)))
    print(tag,result['valid'],result['under2'],result['rejects'])
def witness(tag,path):
    sys.path.insert(0,str(B/'coord'))
    import probe as p
    import family as f
    import trace as t
    import numpy as np
    d=read(B/'coord/source_probe.json');offs=read(J/'coord/scene/offsets.json')
    assert t.seed==394304 and t.r0=='044_LF_a11_2' and d['uid']==391761 and len(t.p)==51
    t.pose[:3,3]=t.T[:3,3]+t.T[:3,:3]@np.array(t.v['T_source_world_from_camera'])[:3,3]+np.array(offs['delta_model'][44])
    with np.load(read(p.R/'config_C.json')['capture_box_mask']) as x:
        f.pt=t.world(x['xyz_model'][d['uid']].astype(float))
    f.ids=np.asarray(d['uids']);f.seed=d['uid']
    assert np.linalg.norm(f.pt-t.pt-[0,0,offs['dz_m'][1]])<.0003
    row=f.describe(tag,path)
    save(B/'families'/(tag+'.json'),dict(row,probe=t.r0,beams=len(t.p),tool=sha(__file__),source_id=d['uid'],
       projector=sha(t.__file__),family=sha(f.__file__),physical_evidence=sha(B/'coord/source_probe.json')))
    print(tag,row['stats']['focus'],row['transmission_loss'])
if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    if sys.argv[1]=='check':
        import cases as c,tempfile
        with tempfile.TemporaryDirectory() as out:
            c.vis=Path(out)
            pairs(20000,'20000',J/'eval/20000')
        sys.exit()
    stage=int(sys.argv[1])
    assert stage in range(10000,35001,5000)
    tag='Z'+str(stage//1000)
    base=J/'scale_z'/str(stage)
    ck=base/'run'/f'complete_{stage:06d}.pt'
    proof=read(base/'receipt.json')
    assert proof['last']==stage and proof['sha256']==read(ck.with_suffix('.pt.json'))['sha256']
    assert proof['evaluation']==sha(base/'eval/manifest.json')
    if sys.argv[2:]==['pairs']:
        pairs(stage,tag,base/'eval')
    else:
        subprocess.run([P,'-Bu',__file__,str(stage),'pairs'],check=True)
        subprocess.run(['bash',B/'coord/guard/run_guard.sh','eval',tag,'--corrected','--step',str(stage),'--checkpoint',ck],check=True)
        witness(tag,ck)

