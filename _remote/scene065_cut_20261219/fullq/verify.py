"""Lightweight, offline validation of published metadata. No model or image access."""
import hashlib,json,ast
from pathlib import Path
D=Path(__file__).resolve().parent
def read(name):
    return json.loads((D/name).read_bytes())
def digest(name):
    return hashlib.sha256((D/name).read_bytes()).hexdigest()
for f in D.glob('*.py'):
    ast.parse(f.read_bytes(),str(f))
assert read('verified.json')=={r['file']:r['verified_sha256'] for r in read('model_source.json')['files']}
assert len(read('verified.json'))==15
fixed=read('fixed.json')['outputs']
for case,n in [('fixed',0),('pe',3),('anchor',1)]:
    summary=read(case+'.json')
    metrics=read(case+'_geometry.json')
    assert summary['source_code_sha256']==digest('bound.py')
    assert summary['seed']==42 and summary['model']=='Qwen/Qwen-Image-2.1-Turbo'
    assert [o['raw'] for o in summary['outputs']]==[45,60,75,95]
    assert metrics['passes_both']==n and len(metrics['frames'])==4
    for row,frame,source in zip(summary['outputs'],metrics['frames'],fixed):
        i=row['raw']
        assert source['raw']==frame['raw']==i and source['source_sha256']==row['source_sha256']
        assert row['reference_raw']==10 and row['outside_changes']==0
        assert row['steps']==frame['forward_calls']==8
        assert row['owner_pixels']['front_left']==row['owner_pixels']['front_right']==0
        assert frame['passes_both']==(frame['landmark']['ok'] and row['shape']['accepted'])
        if i==95:
            assert not row['applied'] and row['changed_px']==0 and not frame['passes_both']
        if case!='fixed':
            name='prompt%03d.json'%i
            pe=read(name)
            assert digest(name)==row['binding']['pe_sha256']
            assert pe['raw']==i and pe['model']=='Qwen/Qwen-Image-2.1-PE-I2I'
            assert pe['inputs']==[source['binding']['input_sha256'],source['binding']['fixed_reference_sha256']]
            if case=='pe': assert row['prompt']==pe['answer']['rewritten_prompt']
            if case=='anchor': assert row['binding']['rectifier_sha256']==digest('anchor.py')
    print(case,n,'of',len(metrics['frames']),round(sum(t['seconds'] for t in metrics['frames']),2))
assert not read('conditional_anchor.json')['all_pass']

