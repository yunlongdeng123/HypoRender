"""Raw069 control for the single high-leverage static lineage found in Z05."""
import sys,json,os
from pathlib import Path
H=Path(__file__).resolve().parent
old=H.parent/'s1_h35_20261227/coord/guard'
sys.path.insert(0,str(old))
import road_sparse as r
from cpu_data import read,sha,R1,W,checkpoint,identity
import numpy as np
J10=W/H.name
assert os.environ['CUDA_VISIBLE_DEVICES']==''
def main(tags):
    src=read(old/'witness67.json')['source']
    uid=src['uid0']
    row=identity(R1)
    assert uid==135177 and row['row'][uid]==src['row0'] and row['raw'][uid]==src['raw']
    grid=r.d.grids(r.d.load_meta())
    views={(v['raw'],v['camera']):v for v in read(read(R1/'config_C.json')['front3_views'])}
    keys=[(69,1),(69,3)]
    yy=[grid[k]['native'] for k in keys]
    beam,left,right=np.intersect1d(yy[0]['beam'],yy[1]['beam'],assume_unique=True,return_indices=True)
    assert len(beam)==386
    for tag in tags:
        path=r.g.entries['Z05'][0] if tag=='A' else J10/tag/'job/formal_SH/complete_005000.pt'
        z=read(H/f'score/records/{tag}.json')
        ev=W/'s1_h35_20261227/coord/eval/Z05' if tag=='A' else J10/'score'/tag
        assert z['manifest']==sha(ev/'manifest.json')
        info=read(ev/'manifest.json')
        a=checkpoint(path,5000,'SH',R1,extra=True)
        assert a['digest']==z['checkpoint']==info['checkpoint'] and not a['smoke']
        a['sd']=np.exp(a['sd'])/r.fac
        a['op']=r.expit(a['op'])
        hits=[];proof=[]
        for (i,j),m,ix in zip(keys,yy,[left,right]):
            ref={k:v[ix] for k,v in m.items()}
            x,y=ref['x'],ref['y']
            name=f'{i:03d}_{r.d.CAM[j]}.npz'
            f=ev/'depth'/name
            assert sha(f)==info['depth'][name]
            with np.load(f) as file:op=file['static_alpha'][y,x];err=file['static_z'][y,x]-ref['z']
            outputs,q=r.evaluate(a,r.camera('Z05',a,views,i,j),ref,uid)
            outputs['gpu']=(op,err)
            mark={k:(v[0]>=.5)&(abs(v[1])<=.15+.025*ref['z']) for k,v in outputs.items()}
            q.update(flag_mismatch=int((mark['gpu']!=mark['all']).sum()),mean_abs_depth_replay_m=float(abs(outputs['all'][1]-err).mean()))
            proof.append(q);hits.append(mark)
        both={k:hits[0][k]&hits[1][k] for k in hits[0]}
        counts={k:int(v.sum()) for k,v in both.items()}
        assert counts['gpu']==read(H/f'score/time/{tag}.json')['road']['69']['static']['good']
        report=dict(sources={p:sha(old/p) for p in ['road_sparse.py','road_near.py','witness67.json','gpu69.json']},seed=src,tag=tag,
           source=sha(__file__),checkpoint=a['digest'],surviving=int((a['lineage']==uid).sum()),n=len(beam),
           camera=proof,counts=counts,matched_replay=all(p['flag_mismatch']==0 for p in proof),
           net_excluding_near_family=counts['minus_family']-counts['all'])
        if tag=='A':assert counts['minus_family']==read(old/'gpu69.json')['result']['static']['69']['by_method']['mute10']['both_ok']
        dest=H/'near'/f'{tag}.json'
        dest.parent.mkdir(exist_ok=True)
        dest.write_text(json.dumps(report,indent=1,allow_nan=False)+'\n')
        print(tag,counts,report['surviving'],[(v['n_contributors'],v['flag_mismatch']) for v in proof])
        del a
if __name__=='__main__':main(sys.argv[1:])
