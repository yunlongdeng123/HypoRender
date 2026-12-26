from run import *
import verify_run
def check():
    assert (F/'gpu.exit').read_text().strip()=='0'
    r=m.read(K/'records/gpu.json')
    assert r['hardware']['boot']==m.boot()
    assert r['hardware']['gpu']==subprocess.check_output(['nvidia-smi','--query-gpu=uuid,name,memory.total','--format=csv,noheader'],text=True).strip()
    assert r['seal']==m.sha(K/'records/frozen.json') and r['checkpoint']==m.PIN
    assert m.sha(F/'plan.npz')==r['adapter']['plan_sha256']
    count=0
    for kind in ['probe']+(['clip_road','clip_split'] if r['gate']['pass'] else []):
        folder=F/kind;log=m.read(folder/'complete.json')
        assert log['hardware']==r['hardware'] and log['updates']==0
        assert set(log['views'])=={f'{i:03}_{k}' for i,k in m.pairs(log['stage'])}
        for key,entry in log['views'].items():
            assert entry['delete_a3_max']==0 and entry['sha']==m.sha(folder/(key+'.npz'))
            count+=1
        m.save(K/'records'/(kind+'.json'),log)
    assert count==r['views']
    assert not verify_run.idle()
    os.sync()
    print('OK',m.boot(),count,r['gate']['pass'])
if __name__=='__main__':check()
