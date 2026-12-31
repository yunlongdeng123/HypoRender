"""Reuse the immutable evaluator. Merge S10 sufficient statistics only at paired reduction."""
import sys,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from build_runtime import HERE,J,PRIOR,SCAN,put,sha,one
SEAL={'score_scan':'399e5b01cc93165b45b87c37fd3a64027275814422a3745c0fcab8a57b924927',
      'compare_scan':'54e7b18d8b6b5ae60db3cccc24189568b8d0a6f709bf18a8e974a120f26fac29',
      'score_range':'fb43a69038f47e644704cdcbf6e658b2c17e53e548886d72358cd82fd6a434ab',
      'review':'4320737d2b833dbda662db2c28bdcf6c34f6c6100f32ade0a716d177016c4058'}
JOIN="""
def join_s10(ctx,docs,obs,align,hashes):
    if ctx['test']:return
    root=e.W/'s1_scan_20261230/score'
    assert e.sha(root/'summary.json')=='7948b7750384478d5e93a6a3a32ae4eee1e97ee28494d00c114ffbdeaae8d652'
    prov=e.read(root/'summary.json')['provenance']
    assert prov['contract']['checkpoint']=='492dc9c7179f37bcf5378b7df3de55ec7c2b498f0eee3484b4788696c135ebad'
    assert prov['contract']['manifests']['S10']==e.sha(root.parent/'F10/manifest.json')
    frames=[];old=[];pairs=[]
    for path,raws in sc.groups(ctx):
        p=root/path.name
        assert e.sha(p)==prov['blocks'][path.name]
        h=sc.read_block(dict(ctx,id=prov['fingerprint']),p,raws)
        frames+=h['frames'];old+=h['objects'];pairs+=h['registration']
    cur=docs['G10']
    assert len(frames)==len(cur['images']) and len(old)==len(obs) and len(pairs)==len(align)
    for a,b in zip(cur['images'],frames):
        assert key(a)==key(b) and a['gt_rgb']==b['gt_rgb'] and a['ssim_centers']==b['ssim_centers']
        for k in ['pixels',*FROZEN]:assert a['background'][k]==b['background'][k]
        a['background']['S10']=b['background']['S10']
    for a,b in zip(obs,old):
        assert a['index']==b['index'] and sc.metadata(a['scores'])==sc.metadata(b['scores'])
        if 'outside' in a:
            assert a['outside']['pixels']==b['outside']['pixels']
            a['outside']['S10']=b['outside']['S10']
    for a,b in zip(align,pairs):
        for k in ['raw','actor','beam_sha','pair','beams']:assert a[k]==b[k]
        for grid in sc.GRIDS:
            assert a[grid]['real']==b[grid]['real']
            a[grid]['S10']=b[grid]['S10']
    docs['S10']=dict(images=frames,objects=[r['scores'] for r in old])
    hashes['prior_summary']=e.sha(root/'summary.json')
"""
def make(name):
    p=SCAN/(name+'.py')
    assert sha(p)==SEAL[name]
    src=p.read_text()
    if name in ('score_scan','compare_scan'):
        src=src.replace('S10','G10').replace('s1_scan_20261230','s1_geometry_20261231')
    if name=='compare_scan':
        src=one(src,'def collect(ctx):',JOIN+'\ndef collect(ctx):')
        src=one(src,'    return docs,obs,align,hashes','    join_s10(ctx,docs,obs,align,hashes)\n    return docs,obs,align,hashes')
        src=one(src,'for ref in FROZEN:',"for ref in [k for k in models if k!=tag]:")
        src=one(src,'for base in FROZEN:',"for base in [k for k in docs if k!=tag]:")
    if name=='review':
        src=src[:src.index('def interventions()')]+src[src.index('def main()'):]
        src=src.replace('same_initialization','same_input_before_seed_replacement')
        src=one(src,"[('I10',I),('S10',J)]","[('S10',PRIOR),('G10',J)]")
        src=one(src,"d['S10']['actors']","d['G10']['actors']")
        src=one(src,"d['I10']['actors']","d['S10']['actors']")
        src=one(src,"method='camera-dependent vehicle scan time'","method='observed static support + per-centre sensor readout'")
        src=one(src,'edits=interventions(),',"cover=sha(J/'cover/manifest.json'),rolling=sha(J/'rolling/rolling.json'),")
    compile(src,p.name,'exec')
    put(HERE/p.name,src.encode())
if __name__=='__main__':
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
    for n in SEAL:make(n)
