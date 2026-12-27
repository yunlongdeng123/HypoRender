"""Determine provable clone births among H15 raw044 left-camera occluders.
Read only the earlier CPU state export, formal text logs, and the training source.
The birth tags are for live rows, so allow arbitrary holes in every original batch.
"""
import hashlib
from pathlib import Path
import numpy as np, json, re, collections
W=Path('/root/autodl-tmp/_wsjob')
J=W/'s1_nearfield_20261227'
S=W/'s1_surface_20261226/D'
D=W/'s1_d_scale_20261227'
H=W/'s1_d_hires_20261227'
sg,stats={},{}
for p,log in [(S/'job/formal_R','run.log'),(S/'job/formal_SH','run.log'),(D/'10k/job/formal_SH','../10k.log'),(H/'15k/job/formal_SH','../15k.log')]:
 for r in map(json.loads,(p/'sgcm.jsonl').read_text().splitlines()): sg[r['step']]=r['cloned']+2*r['split_parents']
 for r in map(json.loads,re.findall(r'TOPOLOGY (\{.*?\})',(p/log).read_text(errors='replace'))):
  if r['branch']=='static':stats[r['step']]=r['after']-r['before']
a=np.load(J/'H15.npz'); u=a['uid']; l=a['lineage'];b=a['birth']
f=np.load(J/'rays/044_LF_a11_2.npz')
fi=np.searchsorted(u,f['uid']);fi=fi[l[fi]==394304]
assert len(fi)==588 and np.all(np.diff(u)>0) and np.all(np.diff(b)>=0)

root=Path(__file__).resolve().parent
R=S/'runtime'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check(path,tokens):
    p=R/path
    content=p.read_text()
    assert all(token in content for token in tokens),path
    build=json.loads((S/'build.json').read_bytes())['files']
    if path in build:assert sha(p)==build[path]
    return sha(p)
cfg=json.loads((R/'config_C.json').read_bytes())
assert cfg['contract'] and cfg['no_time_split'] and cfg['percent_dense']==.01
assert set(sg)==set(range(550,15000,100)) and set(stats)==set(range(600,15000,100))
assert np.array_equal(u[np.searchsorted(u,f['uid'])],f['uid'])
assert all(t in stats for t in b[fi]) and len(np.unique(b[fi]))==35
assert str(a['digest'])==json.loads((H/'15k/job/complete.json').read_bytes())['sha256']
pins={
'code/models.py':['self.research_next_uid+=count','self.research_uid=self.research_uid[keep]'],
'base_code/confidence.py':['self.abc_birth = self.abc_birth[keep]','torch.full((count,), self.abc_step'],
'base_code/editable_models.py':['self.t_grad=False;self.no_time_split=True'],
'engine/scene/gaussian_model.py':['self.densify_and_clone(grads,','self.densify_and_split(grads,','grad_t_threshold, N=2','flatten().repeat(N)','if not self.no_time_split:'],
'engine/scene/hybrid_sgcm_helpers.py':['model._sgcm_lineage_ids[parent_indices]'],
'engine/scene/paper_sgcm.py':['parents = torch.cat((clone_ids, split_ids, split_ids))']}
proof=dict(source=sha(Path(__file__)),run=str(a['digest']),sources={k:check(k,v) for k,v in pins.items()},
    observed_uid_sha256=hashlib.sha256(np.sort(u[fi]).astype('<i8').tobytes()).hexdigest(),
    seed=394304,raw=44,camera='CAM_FRONT_LEFT',target='a11',eligible=len(fi),
    clone_gate={'static_t_grad':False,'no_time_split':True,'min_screen_grad':cfg['densify_grad_threshold'],
      'max_sigma_m':'0.01 * max(1, norm(xyz_model) * scene_extent - 1) * editable_raster_unit_scale',
      'base_m':cfg['percent_dense']*cfg['editable_raster_unit_scale']},
    logic=['Generic batches first allocate a contiguous clone prefix, then a suffix containing two copies of the same ordered parent lineage list, S children per copy.',
           'The SGCM additions between adjacent generic steps are known from cloned + 2 * split_parents before any child rejections.',
           'Use surviving UID boundaries to bound the exclusive batch end E and starting UID. No assumptions on the lineage of missing rows.',
           'For every possible E and S, two surviving split children at E-k and E-k-S must have equal lineage for each k from 1 through S.',
           'Only mismatches of observed siblings disprove a suffix. A zero-length suffix is always included.',
           'A row strictly preceding every compatible split suffix must have been born by cloning. The ancestral path is not identified.'],
    by_birth={})
def classify(t):
    # Half-open ranges. Sorted UIDs encode allocation order, regardless of pruning.
    lo,hi=np.searchsorted(b,[t,t+1])
    assert 0<lo<hi<len(u) and t%100==0
    start_min=int(u[lo-1])+1+(sg[t-50] if b[lo-1]<t-50 else 0)
    future=np.searchsorted(b,t+100)
    after=int(u[future]) if future<len(u) else int(a['next_uid'])
    end_min=int(u[hi-1])+1
    end_max=min(int(u[hi]),after-sg[t+50])
    assert start_min<=int(u[lo]) and end_min<=end_max
    j=fi[b[fi]==t]
    h=np.full(end_max-start_min,-1,dtype=np.int64)
    h[u[lo:hi]-start_min]=l[lo:hi]
    trials=0
    compatible=[]
    # Relax the bounds by ignoring net point counts and any later pruning.
    for e in range(end_min-start_min,end_max-start_min+1):
        trials+=e//2+1
        compatible.append((0,e))
        ss=np.arange(1,e//2+1)
        for k in range(1,e//2+1):
            if not len(ss):break
            done=ss<k
            if done.any():
                compatible.extend((int(s),e) for s in ss[done])
                ss=ss[~done]
            if h[e-k]<0:continue
            lhs=h[e-k-ss]
            ss=ss[(lhs<0)|(lhs==h[e-k])]
        compatible.extend((int(s),e) for s in ss)
    best=0
    for s,e in compatible:
        if not s:continue
        left=h[e-2*s:e-s]
        right=h[e-s:e]
        both=(left>=0)&(right>=0)
        assert np.array_equal(left[both],right[both])
        best=max(best,int(both.sum()))
    lower=start_min+min(e-2*s for s,e in compatible)
    return dict(n=len(j),first=int(u[j].min()),last=int(u[j].max()),
      batch_start_lower=start_min,end_range=[end_min,end_max],allocations_tested=trials,
      compatible=len(compatible),max_matched_pairs=best,split_count_max=max(s for s,e in compatible),
      split_start_lower=lower,gap=lower-int(u[j].max()),certain_clone=int((u[j]<lower).sum()),
      seed_survivors=int((l[lo:hi]==394304).sum()),seed_certain_clones=int(((l[lo:hi]==394304)&(u[lo:hi]<lower)).sum()))
for t in map(int,np.unique(b[fi])):
    proof['by_birth'][t]=classify(t)
for name in ['n','allocations_tested','compatible','certain_clone','seed_survivors','seed_certain_clones']:
    proof[name]=sum(item[name] for item in proof['by_birth'].values())
proof['smallest_gap']=min(item['gap'] for item in proof['by_birth'].values())
proof['matched_pairs_min']=min(item['max_matched_pairs'] for item in proof['by_birth'].values())
assert proof['n']==proof['certain_clone']==588 and proof['smallest_gap']>0
print({k:v for k,v in proof.items() if k!='by_birth'})
print(proof['by_birth'][13800])
(root/'clone_proof.json').write_text(json.dumps(proof,indent=1)+'\n')

