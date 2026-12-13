"""Bundle small verified summaries as local file data. Examples appear only after acceptance."""
from pull_review import RUN, ART, PAGE, read, write, store, sha
import json
def compile_review():
    q=PAGE/'checks'
    media=read(q/'manifest.json')
    probe=read(q/'probe_summary.json')
    audit=read(q/'summary.json')
    assert media['run']==audit['run']==RUN and media['checkpoint']==audit['checkpoint']==probe['checkpoint']
    assert media['recam_windows']*121==audit['recam_frames']
    assert probe['cold_replay_equal'] and probe['restored'] and probe['cpu_max']['owner_mismatch_pixels']==0
    smoke=read(q/'smoke_gate.json') if media['smoke_gate_sha256'] else None
    complete=read(q/'complete.json') if audit['complete'] else None
    if smoke:
        assert smoke['requirements']['paired_cuda_seconds']>=600
        assert smoke['binding_sha256']==media['binding_sha256']
    if complete:
        assert complete['status']=='SCENE065_GPU_COMPLETE' and complete['summary']['recam_frames']==726
        assert complete['smoke_gate_sha256']==media['smoke_gate_sha256']
    for item in media['files']:
        assert sha(PAGE/'media'/item['path'])==item['sha256'],item['path']
    data=dict(media=media,audit=audit,probe=probe,smoke=smoke,complete=complete)
    store(PAGE/'data.js',('window.scene065='+json.dumps(data,separators=(',',':'),ensure_ascii=False)+';\n').encode())
    print('review ready',len(media['files']),audit['recam_frames'])
if __name__=='__main__':compile_review()
