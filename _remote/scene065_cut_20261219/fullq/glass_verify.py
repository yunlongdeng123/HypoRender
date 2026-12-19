"""Offline raw095 visibility and identity checks. Uses only user-deliverable receipts."""
from verify import read,digest
glass=read('glass.json')
rows=glass['outputs']
assert len(rows)==1 and rows[0]['raw']==95 and rows[0]['clipped']
row=rows[0]
b=row['binding']
pe=read('pe.json')
orig=pe['outputs'][3]
assert (pe['model'],pe['seed'],pe['revision'])==(glass['model'],glass['seed'],glass['revision'])
assert row['source_sha256']==orig['source_sha256'] and row['steps']==8
for k in ('pe_sha256','proof','input_sha256'):
    assert b[k]==orig['binding'][k]
assert b['guide_sha256']==digest('glass.py')
assert b['raw010_original_sha256']==orig['binding']['fixed_reference_sha256']
assert b['fixed_reference_sha256']!=b['raw010_original_sha256']
assert row['outside_changes']==0
qa=read('glass_geometry.json')['frames'][0]
assert qa['forward_calls']==8 and qa['raw']==95
assert not qa['landmark']['input_red']
assert qa['landmark']['ok']==(not qa['landmark']['generated_red'])
assert qa['passes_both']==(qa['landmark']['ok'] and row['shape']['accepted'])
choice=read('conditional_glass.json')
assert [t['route'] for t in choice['frames']]==['pe','pe','pe','glass']
for a,z in zip(choice['frames'],pe['outputs'][:3]+rows):
    assert a['sha256']==z['sha256'] and a['raw']==z['raw']
assert choice['all_pass']==all(a['selected'] for a in choice['frames'])
print('raw095',row['shape'],qa['landmark']['ok'],'four',choice['all_pass'])

