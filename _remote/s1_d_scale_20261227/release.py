from launch import *
def main():
    assert Path('/dev/nvidia0').exists() and int((G/'controller.exit').read_text())==0
    d=read(G/'completed.json')
    assert gpu()==d['gpu'] and d['updates']==10000
    assert d['smoke']==sha(G/'engineering/passed.json')
    history=PIN
    for n in ('10k','15k'):
        j=G/n/'job';r=read(j/'complete.json')
        assert sha(j/'complete.json')==d['checkpoints'][n] and r['hardware']==d['gpu']
        assert r['updates']==5000 and r['parent_sha256']==history
        history=r['sha256']
        assert r['evaluation']['sha256']==sha(j/'holdout/manifest.json')
        p=Path(r['checkpoint'])
        if p.is_symlink():
            assert p.resolve().is_relative_to(mount()) and read(p.with_suffix('.cloud.json'))['sha256']==history
        else:assert verify(p)['sha256']==history
    sys.path.insert(0,str(A.parent/'s1_a3_visibility_20261225'))
    import verify_run
    active=verify_run.idle()
    save(G/'release.json',dict(identity=d['gpu'],active=active,verified=time.time(),proof=sha(G/'completed.json')))
    os.sync()
    print('OK',boot(),history)
if __name__=='__main__':main()
