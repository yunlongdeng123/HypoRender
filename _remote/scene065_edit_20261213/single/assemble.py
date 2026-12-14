"""Collect audit receipts that correspond to the published videos."""
from pathlib import Path
from receive import ART,PAGE,sha,read,fetch,store
from pull_review import write

def assemble(final=False):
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
    protected={}
    for case in ('a7_delete','a9_speed'):
        entries=media['cases'][case]['videos']
        if 'protected' not in entries:continue
        base=source+'/preserve/'+case+'/199/'
        local=ART.parent/'single/checks'/base
        for file,raw in fetch([base+'complete.json',base+'audit.json']):
            store(local/Path(file).name,raw)
        record=read(local/'complete.json')
        audit=read(local/'audit.json')
        assert record['audit_sha256']==sha(local/'audit.json')
        assert sha(local/'complete.json')==entries['protected']['front']['complete_sha256']
        assert record['source']['recam']==entries['recam']['front']['complete_sha256']
        assert record['source']['keep']==entries['base_recam']['front']['complete_sha256']
        assert record['source']['gate']==variants['smoke_gate']
        assert record['source']['native']==entries['native']['front']['complete_sha256']
        if case=='a7_delete':assert record['source']['candidate']==variants['selected']
        for doc in (record,audit):
            assert doc['case']==case and doc['frames']==199 and doc['checkpoint']==media['checkpoint']
            assert [row['raw'] for row in doc['rows']]==list(range(199))
            assert doc['code_sha256']==sha(Path(__file__).parent/'preserve.py')
        for k,v in audit['totals'].items():
            assert v==sum(r[k] for r in audit['rows'])
        assert not any(audit['totals'][k] for k in ('core_mismatch','exterior_changed','stable_foreground_changed'))
        assert audit['pedestrian']['protected_changed']==0
        store(root/'metrics'/(case+'_protected.json'),(local/'audit.json').read_bytes())
        protected[case]=dict(audit_sha256=record['audit_sha256'],totals=audit['totals'],pedestrian=audit['pedestrian'])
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
        protected=protected,
        files=len(media['files']),manifest_sha256=sha(root/'manifest.json'),illustrations_sha256=sha(root/'evidence.json'))
    handoff={}
    for k,x in media['cases'].items():
        if 'aligned' not in x['videos']:continue
        item=x['videos']['aligned']['front']
        path=source+'/handoff/'+k+'/complete.json'
        output=root/'metrics'/('handoff_'+k+'.json')
        store(output,dict(fetch([path]))[path])
        record=read(output)
        assert sha(output)==item['complete_sha256'] and record['source']==clips[k]['complete_sha256']
        assert record['code']==sha(Path(__file__).parent/'handoff.py') and record['pins']['code']==sha(Path(__file__).parent/'seam_check.py')
        handoff[k]=dict(source=record['source'], raw=record['changes'], peaks=record['peaks'])
    summary['aligned']=handoff
    if final:
        files={source+'/metrics/editor_check.json':'metrics/editor_check.json',
               source+'/right_local/complete.json':'metrics/right_local.json',
               source+'/q_right/complete.json':'q_right/complete.json',
               source+'/right_candidate/complete.json':'metrics/right_candidate.json'}
        for k,raw in fetch(list(files)):
            store(root/files[k],raw)
        api=read(root/'metrics/editor_check.json')
        assert api['checkpoint']==media['checkpoint'] and api['count']==len(api['rows'])==70
        assert api['mismatches']==0
        assert all(sha(Path(__file__).parent/f)==h for f,h in api['code'].items())
        summary['editor']={k:v for k,v in api.items() if k!='rows'}
        assert all(len(x['windows'])==2 and x['frames']==199 and x['diagnosis']['different_frames']==199 for x in runs.values())
        assert len(runs)==3 and len(protected)==2 and summary['recam']['frames']==597
        assert (root/'profiles.json').is_file() and 'pickup_soft' in media['cases']['a9_speed']['videos']
    if (root/'q_right/complete.json').exists():
        qright=read(root/'q_right/complete.json')
        assert qright['checkpoint']==media['checkpoint'] and qright['camera']=='front_right'
        assert qright['calls']==5 and qright['seed']==42 and qright['num_inference_steps']==40
        assert qright['fixed_reference']==inputs['fixed_reference']
        right=read(root/'metrics/right_candidate.json')
        assert right['checkpoint']==qright['checkpoint'] and right['camera']=='front_right'
        assert right['anchor_raws']==[98,106,112,126,198]
        assert all(right['summary'][k]==0 for k in ('protected_changes','outside_projection_changes','nonstatic_owner_changes','unchanged_frame_edits'))
        published=media['cases']['a7_delete']['videos']['candidate'].get('front_right')
        assert not published or published['complete_sha256']==sha(root/'metrics/right_candidate.json')
        summary['right_front_a7']=dict(calls=5,seconds=qright['seconds'],raw=right['anchor_raws'],
                                       summary=right['summary'],published=bool(published))
    if (root/'metrics/right_local.json').exists():
        right=read(root/'metrics/right_local.json')
        views=media['cases']['a7_delete']['videos']
        assert sha(root/'metrics/right_local.json')==views['right_local']['front_right']['complete_sha256']
        assert right['inputs']['base_recam']==views['base_recam']['front_right']['complete_sha256']
        assert right['inputs']['candidate']==views['candidate']['front_right']['complete_sha256']
        assert right['code_sha256']==sha(Path(__file__).parent/'right_local.py')
        assert right['summary']['stable_changed']==right['summary']['exterior_changed']==0
        assert right['frames']==199 and right['new_recam_calls']==0
        summary['right_local']=right['summary']
    repairs=media['cases']['a9_speed']['videos'].get('pickup_soft')
    if repairs:
        files=[source+'/metrics/pickup_verified.json',source+'/pickup_soft/complete.json']
        for path,raw in fetch(files):
            store(root/'metrics'/('pickup_soft.json' if path.endswith('complete.json') else 'pickup_verified.json'),raw)
        result=read(root/'metrics/pickup_soft.json')
        proof=read(root/'metrics/pickup_verified.json')
        assert repairs['front']['complete_sha256']==proof['sha256']==sha(root/'metrics/pickup_soft.json')
        assert result['prior']==media['cases']['a9_speed']['videos']['protected']['front']['complete_sha256']
        assert result['code']==sha(Path(__file__).parent/'pickup_soft.py') and not result['probe']
        summary['pickup_soft']={k:v for k,v in proof.items() if k!='pairs'}
        summary['pickup_soft']['diagnosis']=result['summary']
    edges=media['cases']['a7_delete']['videos'].get('a7_edge')
    if edges:
        base=source+'/preserve/a7_delete/199/a7_edge_v3/'
        for k,raw in fetch([base+'complete.json',base+'audit.json']):
            store(root/'metrics'/('a7_edge_'+Path(k).name),raw)
        rec=read(root/'metrics/a7_edge_complete.json')
        assert rec['code_sha256']==sha(Path(__file__).parent/'a7_edge.py')
        assert sha(root/'metrics/a7_edge_complete.json')==edges['front']['complete_sha256']
        assert rec['audit_sha256']==sha(root/'metrics/a7_edge_audit.json')
        assert rec['source']['protected']==media['cases']['a7_delete']['videos']['protected']['front']['complete_sha256']
        assert not rec['probe'] and rec['frames']==199
        summary['a7_edge']=rec['summary']
    if (root/'profiles.json').is_file():
        more=read(root/'profiles.json')
        assert more['checkpoint']==media['checkpoint'] and more['frames']==199
        assert more['variants'][1]['clip']==media['cases']['a9_speed']['videos']['base']['front']
        summary['profiles']={'sha256':sha(root/'profiles.json'),'rendered':398,'view':'front',
                             'signed_controls_mps':[r['peak_mps'] for r in more['variants']]}
    if all(x in protected for x in ('a9_speed','a7_delete')) and len(runs)==3:
        files=[source+'/metrics/seam_'+k+'.json' for k in runs]
        summary['seams']={}
        for path,raw in fetch(files):
            target=root/'metrics'/Path(path).name
            store(target,raw)
            z=read(target)
            key=z['case']
            assert z['pins']['merge']==clips[key]['complete_sha256']
            assert z['pins']['code']==sha(Path(__file__).parent/'seam_check.py')
            assert z['diagnostic_only'] and z['cut']==runs[key]['diagnosis']['seam']['first_of_second']
            assert ('protected' in z['streams'])==(key in protected)
            summary['seams'][key]={k:{'hard':round(v['cut_pair']['hard']['mae'],4),
                   'within':round(v['cut_pair']['within_mean'],4),'soft4_peak':v['summary']['soft4']['peak_mae']}
                   for k,v in z['streams'].items()}
    write(root/'experiment.json',summary)
    print('single-variable native views',summary['motion']['receipts'],'front ReCam frames',summary['recam']['frames'])
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--final',action='store_true')
    assemble(parser.parse_args().final)
