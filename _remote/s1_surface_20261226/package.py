"""Small audit records and a few diagnostic plates, no scene or teacher tensors."""
from evaluate_road import *
from PIL import Image
def checks():
    assert not Path('/dev/nvidia0').exists()
    q=read(REC/'road.json');b=read(REC/'deletion.json');v=read(REC/'visual.json')
    assert read(REC/'crossroad.json')['labels']==q['labels']==b['labels']==list('ABCDE')
    jobs={};bind=set()
    smoke=read(G/'D/job/passed.json')
    for n,root in JOB.items():
        r=read(root/'job/complete.json')
        job=jobs[n]={k:r[k] for k in ('hardware','checkpoint','sha256','draws','first','second','training_updates','formal_cuda','finished_utc') if k in r}
        assert r['training_updates']==5000 and r['evaluation']['views']==117
        assert q['audit'][n]['checkpoint']==r['sha256']==v['appearance'][n]['checkpoint']==q['mass'][n]['checkpoint']
        assert r['draws']==jobs['A']['draws']
        for tag in b['summary']:
            u=b['summary'][tag]
            y=q['audit'][n]['summary'][tag]
            assert u['core']==y['vehicle_core'] and u['by_method'][n]['weak']==y['deleted_hole_lt10']
        job.update(path=str(root),receipts={k:sha(root/k) for k in ('build.json','job/complete.json','job/holdout/manifest.json')})
        if n in 'CDE':
            c=read(root/'result.json')
            spec=read(root/'build.json')
            assert sha(root/'build.json')==r['hardware']['build']==read(REC/'preflight.json')['seals'][n]
            assert c['run']==r and r['smoke']==smoke and c['archive']['files']['job/formal_SH/complete_005000.pt']['sha256']==r['sha256']
            assert c['release']['boot']==r['hardware']['boot']!=c['cpu_boot']
            assert c['release']['active']==[] and r['audit']['arms']==[n]
            job.update(archive=c['archive'],release=c['release'],validation=r['audit'],changes=spec['relative_to_B'],analysis_boot=c['cpu_boot'])
            bind.add(r['hardware']['boot'])
    assert len(bind)==1
    d=G/'distill/A01'
    done=read(d/'done.json')
    fresh=read(d/'refresh.json')
    assert all(sha(d/p)==done[k] for k,p in [('teacher_receipt','output/receipt.json'),('replay','replay.json'),('refresh','refresh.json')])
    assert not done['optimizer_steps'] and not done['admitted_for_training']
    assert fresh['key']['student']==jobs['A']['sha256']
    teacher=dict(done=done,replay=read(d/'replay.json'),blocked=fresh['blocked'],stamp=fresh['stamp'],path=str(d),receipt=read(d/'output/receipt.json'))
    m.save(REC/'teacher.json',teacher)
    m.save(REC/'evidence.json',dict(jobs=jobs,shared_smoke=smoke,source=sha(__file__),formal=15000,engineering=smoke['updates'],
           cuda_s=sum(jobs[n]['formal_cuda'] for n in 'CDE'),training_raws=160,views=480,held_raws=39,held_views=117,
           protocol='Only raw % 5 != 4 used for fitting. Geometry fixed before per-camera fitting. No teacher training or transfer of scene weights.',
           code={str(z.relative_to(A)):sha(z) for z in sorted(A.rglob('*')) if z.is_file() and z.suffix in ('.py','.sh')}))
def pictures(names):
    figs=G/'figures'
    figs.mkdir(exist_ok=True)
    prep,ll=logs(names)
    for i in (69,94):
        plates=[]
        for k in (1,3):
            triples=[]
            for j,n in enumerate(names):
                u=m.load(i,k,prep,[ll[j]])
                f=f'{i:03}_{m.CAM[k]}.png'
                pred=JOB[n]/'job/holdout/pred'/f
                root=G/'appearance/A' if n=='A' else G/n/'appearance'
                rgb=np.array(Image.open(pred))
                view=np.array(Image.open(root/'pred'/f))
                triples.append(np.hstack([u['gt'],rgb,view]))
            plates.append(np.vstack(triples))
        for k,plate in zip((1,3),plates):
            Image.fromarray(plate).save(figs/f'camera{i:03}_{k}.png',compress_level=5)
    items=[]
    for path in sorted(figs.glob('*.png')):
        with Image.open(path) as im:
            assert im.size==(1440,320*len(names)) and im.mode=='RGB'
            im.verify()
        items.append(dict(file=path.name,sha256=sha(path),bytes=path.stat().st_size))
    assert len(items)==9
    m.save(REC/'figures.json',items)
    print('Verified diagnostic plates',len(items),sum(v['bytes'] for v in items))
if __name__=='__main__':
    checks()
    pictures('ABCDE')

