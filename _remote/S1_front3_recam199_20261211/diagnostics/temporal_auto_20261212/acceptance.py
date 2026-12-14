"""Independent raw PNG assessment and small, whitelisted playback media."""
from selection import A,P,e,q,t,np,Image,save,source,judge,describe
from pathlib import Path
import hashlib,os,time,sys,shutil
from scipy.ndimage import map_coordinates
from collections import Counter
REVIEW=A/'review'
R=t.JOB/'recam'
def aligned(im,i):
    xy=np.array(e.ROWS[i]['lamps'])
    x=np.linspace(-.59,.59,96)*np.ptp(xy[:,0])+xy[:,0].mean()
    y=np.interp(x,xy[:,0],xy[:,1])[None,:]+np.linspace(.02,.52,40)[:,None]*np.ptp(xy[:,0])
    xx=(np.broadcast_to(x,y.shape)+.5)*832/480-.5
    yy=(y+.5)*555/320-.5-38.
    return np.stack([map_coordinates(c,(yy,xx),order=1) for c in im.transpose(2,0,1)],-1)

def audit_windows(receipts):
    streams={}
    for start,rec in zip((0,78),receipts):
        assert q.sha(rec['path'])==rec['sha256']
        proof=q.read(Path(rec['path']))
        assert proof['identity']['steps']==proof['finite_model_outputs']==50
        assert proof['identity']['checkpoint_sha256']==q.EXPECTED
        assert proof['identity']['seed']==0
        assert len(proof['frames'])==121 and [r['raw'] for r in proof['frames']]==list(range(start,start+121))
        streams[start]={r['raw']:r for r in proof['frames']}
    def read(k,i):
        r=streams[k][i]
        assert q.sha(r['path'])==r['sha256']
        im=e.load(Path(r['path']),'RGB')
        assert im.shape==(480,832,3)
        return im
    def region(img):
        return img[312:368,348:471]
    def pair(img,prev):
        return dict(full=e.mae(img,prev),rear=e.mae(region(img),region(prev)))
    overlap=[]
    inside={0:[],78:[]}
    joint=[]
    last={}
    for i in range(199):
        frames={k:read(k,i) for k in streams if i in streams[k]}
        if len(frames)==2:
            overlap.append(dict(raw=i,**pair(frames[0],frames[78])))
        for k,im in frames.items():
            if k in last:
                inside[k].append(dict(raw=i,**pair(im,last[k])))
            last[k]=im
        image=frames[0 if i<=98 else 78]
        if i:
            item=dict(raw=i,**pair(image,last['merged']))
            if i>=58:
                item.update(aligned=e.mae(aligned(image,i),aligned(last['merged'],i-1)))
            joint.append(item)
        last['merged']=image
    assert len(overlap)==43
    def stats(rows,key='rear'):
        return dict(describe([x[key] for x in rows]),peak_raw=max(rows,key=lambda x:x[key])['raw'])
    return dict(raw000_198=stats(joint),raw057_198=stats(joint[57:]),aligned=stats(joint[57:],'aligned'),
            raw095_120=stats(joint[95:120]),seam=joint[98],full=stats(joint,'full'),overlap=stats(overlap),
            windows={str(k):stats([x for x in seq if 96<=x['raw']<=120]) for k,seq in inside.items()},
            checks={str(i):joint[i-1] for i in (57,99,103,104,112,119,173,198)},pairs=joint,same=overlap)

def before():
    receipts=[]
    for j in [0,78]:
        f=R/f'runs/delete_a9_qwen/CAM_FRONT/w{j:03}_{j+120:03}_steps50/complete.json'
        receipts.append(dict(path=str(f),sha256=q.sha(f)))
    obs=audit_windows(receipts)
    save(A/'before.json',obs)
    print('BASELINE',obs['checks'],obs['raw095_120'],obs['aligned'],flush=True)
    return obs

def media_file(path):
    path=Path(path)
    return dict(name=path.relative_to(REVIEW).as_posix(),bytes=path.stat().st_size,sha256=q.sha(path))

def counts():
    calls={}
    for dst in sorted(A.glob('*/groups/C/03_object')):
        logs=[q.read(p) for p in sorted(dst.glob('raw*.json'))]
        if logs:
            assert all(x['num_steps']==40 and x['status']=='prediction_complete' for x in logs)
            calls[dst.parts[-4]]=dict(n=len(logs),seconds=sum(x['seconds'] for x in logs),peak_gib=max(x['peak_reserved_gib'] for x in logs))
    return calls

def export():
    proof=q.read(A/'merged/complete.json')
    assert proof['cut_between_raw']==[98,99] and proof['steps']==50
    assert proof['native_window_frames']==242 and proof['merged_frames']==199
    assert proof['changed_input_raw']==list(range(57,199))
    selection={r['raw']:r for r in q.read(A/'selected/manifest.json')['rows']}
    assert sorted(selection)==list(range(199))
    summary=judge({i:r for i,r in selection.items() if i>=57},range(57,199),True)
    assert summary['passed']
    base=before()
    after=audit_windows(proof['window_receipts'])
    overlap=q.read(Path(proof['overlap_metrics']['path']))
    for left,right in zip(overlap['merged_transitions'],after['pairs']):
        assert left['to_raw']==right['raw'] and left['rear']==right['rear'] and left['full']==right['full']
    metrics=q.read(A/'protocol.json')['recam']
    failures=[]
    if after['raw095_120']['peak']>metrics['raw095_120_peak']:
        failures.append('target')
    if after['checks']['173']['rear']>metrics['transition_172_173']:
        failures.append('holdout')
    if after['seam']['full']>metrics['seam_full']:
        failures.append('seam')
    if after['aligned']['p95']>=base['aligned']['p95'] or after['aligned']['peak']>=base['aligned']['peak']:
        failures.append('tail_global')
    media=[]
    records=[]
    (REVIEW/'recam').mkdir(exist_ok=True,parents=True)
    for i,frame in enumerate(proof['rows']):
        row=selection[i]
        assert frame['raw']==row['raw']==i and frame['donor_start']==(0 if i<=98 else 78)
        assert frame['composite_sha256']==row['sha256']==q.sha(A/f'selected/{i:03}/delete_a9.png')
        assert frame['provenance_sha256']==q.sha(A/f'selected/{i:03}/provenance.json')
        assert frame['sha256']==q.sha(A/f'merged/{i:03}.png')==q.sha(frame['donor_path'])
        assert frame['rgb_sha256']!=frame['input_rgb_sha256']
        assert q.sha(A/f'selected/{i:03}/a20.png')==row['actor_sha256']
        assert row['checkpoint_sha256']==q.EXPECTED and row['outside_union']==0 and row['baseline_exact']
        if i>=57:
            assert row['upper_error']==row['lower_error']==0
            qp=REVIEW/f'qwen/raw{i:03}.png'
            q.link(A/f'selected/{i:03}/delete_a9.png',qp)
            media.append(media_file(qp))
        else:
            assert row['sha256']==source(i)['sha256']
        view=REVIEW/f'recam/raw{i:03}.webp'
        with Image.open(frame['path']) as src:
            src.convert('RGB').save(view,format='WEBP',quality=90,method=4)
        media.append(media_file(view))
        records.append(dict(raw=i,kind=row['kind'],riskBefore=row['risk_before'],riskAfter=row['risk_after'],
            qwen=row['sha256'],actor=row['actor_sha256'],recam=frame['sha256'],input_rgb=frame['input_rgb_sha256'],
            source_layers_sha256=row['source_layers_sha256'],reference_sha256=row['reference_sha256'],
            original_input=row['original_input_sha256'],static=row['static_sha256'],actor_input=row.get('input_sha256'),
            actor_prediction=row.get('output_sha256'),actor_anchor=row.get('anchor'),features=row.get('features'),fit=row.get('fit')))
    video=Path(proof['video']['path'])
    assert q.sha(video)==proof['video']['sha256']
    q.link(video,REVIEW/'result_199_10hz.mp4')
    media.append(media_file(REVIEW/'result_199_10hz.mp4'))
    assert len(media)==342
    data=dict(passed=not failures,errors=failures,checkpoint=q.EXPECTED,training_updates=0,human_verdict=None,
        calls=counts(),protocol=q.read(A/'protocol.json'),qwen=summary,recam=dict(before=base,after=after),
        pilot_reused=sorted(__import__('smoke').PILOT),recam_steps=50,recam_seed=0,qwen_steps=40,qwen_seed=42,
        probe=q.read(A/'probe_decision.json')['rounds'],full=q.read(A/'full_decision.json')['rounds'],
        counts=dict(Counter(x['kind'] for x in records)),preexisting_fallback=[r['raw'] for r in records if r['kind']=='fallback'],
        rows=records,media=media,compared_raw=list(range(57,199)),recam_seconds=proof['real_cuda_sampling_seconds'],
        engineering_recam_seconds=q.read(A/'recam/smoke_complete.json')['real_cuda_sampling_seconds'],
        method_sources={path.name:q.sha(path) for path in A.glob('*.py')},reviewed_at=time.time(),
        max_protected_upper_rgba_error=0,changed_outside_union=0,recam_windows=[0,78],cut=[98,99],
        fresh_upper_preservation=[i for i in range(57,199) if not e.ROWS[i]['preserve_upper']],
        qwen_cold_equal=q.read(A/'cold_complete.json')['bytestream_equal'],
        recam_cold_equal=q.read(A/'recam/smoke_complete.json')['cold_restore_all_frame_hashes_equal'])
    save(REVIEW/'summary.json',data)
    print('REVIEW_READY',len(records),failures,after['raw095_120'],after['checks']['173'],flush=True)

if __name__=='__main__':
    before() if sys.argv[1:]==['--baseline'] else export()
