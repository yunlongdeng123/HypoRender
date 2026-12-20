"""Create the small JSON bundle used by the local and media-free reports."""
from batch import BASE, MODELS, ANCHORS, scores, json, hashfile, read, dump, manifest, np

def collect():
    cpu=BASE/'cpu'
    files={'stp3':[cpu/'stp3'/f'{i}.json' for i in ANCHORS],
        'sparsedrive':[BASE/'sparsedrive/70.json']+[cpu/'sparsedrive'/f'{i}.json' for i in ANCHORS[1:]],
        'uniad':[BASE/'uniad/70.json'],'vad':[BASE/'vad/70.json']}
    paths=[f for m in MODELS for f in files[m]]
    report=scores(paths)
    for p,r in zip(paths,report['results']):
        assert hashfile(p)==r['sha'] and r['device']=='cpu'
        r['source']=p.relative_to(BASE).as_posix()
        r['warning']=r['bounded']['first_error']>.5 or r['bounded']['tracking_error']>1.
        r['history']=[dict(raw=s['raw'],packet=s['packet']) for s in read(p)['steps']]
    assert len(set(str(r['history']) for r in report['results'] if r['raw']==70))==1
    assert len(report['results'])==10
    warm=read(files['vad'][0])
    report['controls']={}
    for kind in ('cold','crop'):
        x=json.loads((cpu/f'vad_{kind}.json').read_bytes())
        assert x['device']=='cpu' and x['adapter']==warm['adapter'] and x['seed']==warm['seed']
        assert x['script']==hashfile(BASE/('crop_probe.py' if kind=='crop' else 'history_probe.py'))
        for row in x['steps']:
            assert row.get('packet',row.get('full'))==hashfile(BASE/'full'/('raw%03d.json'%row['raw']))
            if kind=='crop':assert row['crop']==hashfile(BASE/'packets'/('raw%03d.json'%row['raw']))
        report['controls'][kind]=x['steps'][-1]['xy'][-1][0]
    report['controls']['warm']=warm['steps'][-1]['xy'][-1][0]
    report['images']={str(i):hashfile(BASE/'full'/f'raw{i:03d}_FRONT.png') for i in ANCHORS}
    report['tests']=json.loads((cpu/'tests.json').read_bytes())
    pre=json.loads((cpu/'preflight.json').read_bytes())
    assert pre==dict(mode='cpu-only',anchors=list(ANCHORS),**manifest(MODELS,False))
    report['packet_manifest']=pre['packet_digest']
    dump(cpu/'results.json',report)
if __name__=='__main__':collect()
