"""Collect audit receipts that correspond to the published videos."""
from pathlib import Path
from receive import ART,PAGE,sha,read,fetch,store
from pull_review import write

def assemble():
    root=PAGE/'single/checks'
    media=read(root/'manifest.json')
    variants=read(root/'selected.json')
    source='single/r2'
    motion=read(root/'movement_audit.json')
    inputs=read(root/'qprobe/complete.json')
    replay=read(root/'qprobe/replay.json')
    examples=read(root/'evidence.json')
    assert len(examples['anchors'])==inputs['calls']==len(variants['anchor_raws'])==11
    assert all(all(d.values()) for d in replay['checks'].values())
    assert media['checkpoint']==motion['checkpoint']==inputs['checkpoint']==variants['checkpoint']
    assert examples['transfer_sha256']==variants['selected']==media['cases']['a7_delete']['videos']['candidate']['front']['complete_sha256']
    assert motion['passed'] and motion['counts']['receipts']==1791
    clips={k:v['videos']['recam']['front'] for k,v in media['cases'].items() if 'recam' in v['videos']}
    files=[source+'/gate.json']+[source+f'/metrics/{key}.json' for key,v in clips.items() if v['frames']==199]
    for k,raw in fetch(files):
        store(root/Path(k).relative_to(source),raw)
    assert sha(root/'gate.json')==variants['smoke_gate']
    gate=read(root/'gate.json')
    assert gate['paired_seconds']>=600 and gate['identical_frames']==121
    runs={}
    for key,v in clips.items():
        out=ART.parent/'single/checks'/source/'outputs'/key/'recam/front/complete.json'
        data=read(out)
        assert sha(out)==v['complete_sha256'] and data['gate_sha256']==variants['smoke_gate']
        counts=[len(d['videos']['native']) for d in media['cases'].values()]
        assert data['frames']==v['frames'] in (121,199) and counts==[3,3,3]
        assert data['input_method']==('candidate' if key=='a7_delete' else 'native')
        runs[key]={k:m for k,m in data.items() if k not in ('rows','join')}
        if v['frames']==199:
            metrics=read(root/'metrics'/(key+'.json'))
            assert metrics['output_sha']==v['complete_sha256'] and metrics['frames']==199
            runs[key]['diagnosis']={k:metrics[k] for k in ('seam','different_frames','temporal','top_excess','pixel_checks')}
    summary=dict(task='scene065_edit_20261213/metric/single',run='r2',reference='r1',raw=[0,198],hz=10,
        checkpoint=media['checkpoint'],training_updates=0,human_verdict=None,motion=motion['counts'],
        motion_checks=motion['checks'],motion_sha256=sha(root/'movement_audit.json'),
        fixed_reference={'reference':inputs['fixed_reference'],'seed':inputs['seed'],'steps':inputs['num_inference_steps'],
           'raw':variants['anchor_raws'],'calls':inputs['calls'],'sampling_seconds':inputs['seconds'],
           'extra_replay_calls':replay['calls'],'replay_seconds':replay['seconds'],'matched':replay['checks']},
        a7_removal={'candidate':variants['selected'],'matched_road':variants['road']['matched'],
           'appearance':'a13 same-vehicle colour symmetry prior in newly exposed region only',
           'unobserved_geometry_fixed':False,'right_transfer_used':False},
        recam={'fps':10,'seed':0,'steps':50,'starts':[0,78],'source':{'ego_right_1':'same raw front real image',
          'a9_speed':'edited native image', 'a7_delete':'edited road and vehicle appearance candidate'},
          'condition':{'ego_right_1':'native, rig translated 1 m right', 'a9_speed':'same as source', 'a7_delete':'same as source'},
          'smoke_steps':25,'smoke_cuda_seconds':gate['paired_seconds']+gate['entry']['cuda'],
          'cases':runs,'frames':sum(w['frames'] for w in runs.values()),
          'steps_total_formal':sum(len(w['windows'])*50 for w in runs.values()),
          'seconds_total_formal':sum(z['cuda_seconds'] for w in runs.values() for z in w['windows'])},
        files=len(media['files']),manifest_sha256=sha(root/'manifest.json'),illustrations_sha256=sha(root/'evidence.json'))
    write(root/'experiment.json',summary)
    print('single-variable native views',summary['motion']['receipts'],'front ReCam frames',summary['recam']['frames'])
if __name__=='__main__':assemble()
