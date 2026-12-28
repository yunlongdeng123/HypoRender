"""Only immutable states can be archived. Scoring uses fixed physical evidence, CUDA disabled."""
from driver_z import *
from concurrent.futures import ThreadPoolExecutor
def archive_run(tag):
    folder=ROOT/tag;run=folder/'run'
    receipt=read(folder/'receipt.json')
    formal=receipt['kind']=='formal'
    if not formal:
        gate=read(ROOT/(receipt['mode']+'_passed.json'))
        assert gate[receipt['kind']]==sha(folder/'receipt.json')
    else:
        assert check_eval(folder,receipt)==receipt['evaluation']
    primary=Path(receipt['checkpoint'])
    assert primary.parent==run and read(primary.with_suffix('.pt.json'))['sha256']==receipt['sha256']
    paths=[primary,*[x for x in sorted(run.glob('complete_*.pt')) if x!=primary],run/'restore_probe_complete.pt',*sorted(run.glob('rolling/step_*.pt'))]
    state={}
    for p in paths:
        state[str(p.relative_to(J))]=archive(p,p!=primary or not formal)
        print(time_stamp(),tag,'cloud',p.name,shutil.disk_usage(J).free,flush=True)
    meta=disk()/'meta'/receipt['sha256']
    aux=[A/'driver_z.py',A/'train_z.py',A/'train_z_cpu.json',A/'post_z.py',A/'views/capture.py',A/'views/bindings.py',
         folder/'receipt.json',ROOT/(receipt['mode']+'_passed.json')]
    aux+=[run/x for x in ['roundtrip.json','finished.json','verified_z.json','steps.jsonl','transform.json','request_z.json',
          'confidence_receipt.json','effective_protocol.json','loaded_protocol.json','observed_witnesses.json']]
    if receipt['kind']!='smoke':aux.extend([folder/'eval/manifest.json',folder/'eval/result.json'])
    for path in aux:
        name=str(path.relative_to(J) if path.is_relative_to(J) else path.relative_to(A.parent.parent))
        state[name]=put(path,meta/name)
    save(folder/'archive.json',dict(tag=tag,sha=receipt['sha256'],files=state,free=shutil.disk_usage(J).free,completed=time_stamp()))
def evaluate(tag):
    folder=ROOT/tag
    if not tag.isdigit():return
    path=folder/'eval'
    proof=read(folder/'receipt.json')
    assert check_eval(folder,proof)==proof['evaluation']
    subprocess.run([str(T),'-Bu',str(A/'views/capture.py'),'--tag',tag,'--out',str(path),'--verify'],check=True)
    subprocess.run(['bash',str(A/'views/score.sh'),tag,str(path)],check=True)
    status={}
    for kind in ('metrics','photo','road'):
        f=A/'views/records'/(kind+'_'+tag+'.json')
        status[kind]=sha(f)
    subprocess.run([str(P),'-Bu',str(A/'appearance.py'),tag],check=True)
    status['cross']=sha(A/'views/records'/('cross_'+tag+'.json'))
    subprocess.run([str(T),'-Bu',str(A/'examples.py'),tag],check=True)
    save(folder/'evaluated.json',dict(metric_files=status,finished=time_stamp()))
def main(tag):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    folder=ROOT/tag
    with ThreadPoolExecutor(max_workers=2) as x:
        aa=x.submit(archive_run,tag)
        bb=x.submit(evaluate,tag)
        aa.result();bb.result()
    save(folder/'post.json',dict(archive=sha(folder/'archive.json'),
         evaluation=sha(folder/'evaluated.json') if tag.isdigit() else None,completed=time_stamp()))
    print('POST_OK',tag,flush=True)
if __name__=='__main__':main(sys.argv[1])

