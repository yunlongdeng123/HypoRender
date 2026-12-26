"""Check local report, source provenance and the allowed lightweight publication tree."""
from angular import *
import re,subprocess
R=K/'records'
def main():
    target=R/'verified.json'
    p=read(R/'depth.json')
    assert p['source']==sha(K/'summarize_depth.py')
    assert all(sha(R/n)==h for n,h in p['analyses'].items())
    assert all(sha(K/n)==h for n,h in read(R/'sources.json').items())
    assert read(R/'operator.json')['source']==sha(K/'sky_response.py')
    assert read(R/'operator.json')['max_delta']<=1
    assert sha(K/'wide.py')==read(R/'wide.json')['source']==read(R/'temporal.json')['source']
    assert sha(K/'compare_omni.py')==read(R/'intersection_depth.json')['sources']['source']
    assert read(R/'intersection.json')['sources']['source']==sha(K/'compare_omni.py')
    for fig in read(R/'figures.json'):
        f=H/'figures'/fig['file']
        assert sha(f)==fig['sha256'] and f.stat().st_size==fig['bytes']
    for f in ['records/restrict.json','records/forward.json','records/angular.json','records/control.json','records/no_diff.json']:
        q=read(K/f)
        for n,h in q['models'].items():assert sha(D/(n+'.npz'))==h
        assert q['training']==tr and len(tr)==160
    for f,h in read(H/'road/build.json')['launcher'].items():assert sha(f)==h
    text=(K/'index.html').read_text()
    assert '__DEPTH__' not in text and '__VERDICT__' not in (K/'README.md').read_text()
    assert '免责声明' in text and '免责声明' in (K/'README.md').read_text()
    for f in re.findall(r'(?:href|src)="([^"]+)"',text):
        if f.startswith('#'):assert 'id="'+f[1:]+'"' in text
        else:assert (K/f).is_file()
    assert [r['width'] for r in read(K/'browser.json')]==[1440,780,375]
    assert all(r['views']==64 and r['edits']==8 and not r['errors'] and not r['overflow'] for r in read(K/'browser.json'))
    files={};total=0
    for f in sorted(K.rglob('*')):
        assert not f.is_symlink(),f
        if f.is_dir():
            assert f.parent==K and f.name in ('records','color','seam')
            continue
        if f==target:continue
        assert f.suffix in {'.md','.py','.js','.css','.html','.sh','.json'} and f.stat().st_size<1800000
        f.read_text()
        if f.suffix=='.py':compile(f.read_bytes(),str(f),'exec')
        if f.suffix=='.sh':subprocess.run(['bash','-n',str(f)],check=True)
        if f.suffix=='.json':read(f)
        files[str(f.relative_to(K))]=sha(f)
        total+=f.stat().st_size
    assert total<9000000
    save(target,dict(files=files,payload_bytes=total,experiment=K.name,checkpoint=p['run']['sha256']))
    print('verified',len(files),sha(target),total)
if __name__=='__main__':main()
