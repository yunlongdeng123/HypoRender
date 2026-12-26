from pathlib import Path
import hashlib,json
A=Path(__file__).resolve().parent
prev=A.parent/'s1_visibility_loss_20261225'
W=Path('/root/autodl-tmp/_wsjob')
K=A.parent/'s1_directed_split_20261226'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def edit(f,changes):
    old=prev/f
    pinned=json.loads((prev/'records/verified.json').read_bytes())['files']
    assert sha(old)==pinned[f]
    text=old.read_text()
    for x,y in changes:
        assert text.count(x)==1,(f,x)
        text=text.replace(x,y)
    file=A/f
    file.write_text(text)
def cp(f):edit(f,[])
for f in ('road_masks.py','source_transform.py','stage_space.py','release.py','preflight.py','finish.py','score.py','render.py','support_pair.py'):cp(f)
edit('score_pair.py',[("TRIAL = W/'s1_visibility_loss_20261225/road/score_pred'","TRIAL = W/ROOT.name/'road/score_pred'")])
edit('four.py',[("methods=['road','visibility']","methods=['road','visibility'] # legacy result field denotes the median-only candidate")])
cut=(prev/'export_extra.py').read_text().split('    # Query generation')[1]
edit('export_extra.py',[('    # Query generation'+cut,'')])
edit('worker.py',[
    ("'ray_loss',0)>0 for v in t)","'median_depth',0)>0 for v in t)"),
    ("v['camera_name']==CAMS[0] and 'ray_count'","v['camera_name']!=CAMS[2] and 'median_target'"),
    ("('ray_count' in v['stats'])==(v['camera_name']!=CAMS[0])","('median_target' in v['stats'])==(v['camera_name']==CAMS[2])"),
    ("'ray_loss',0)>0 for v in fulltrace)","'median_depth',0)>0 for v in fulltrace)"),
    ('        drift=[','        import ctypes,gc\n        gc.collect();ctypes.CDLL("libc.so.6").malloc_trim(0)\n        drift=[')])
edit('isolate.py',[
    ("    shutil.copyfile(A/'free_space.py',r/'code/free_space.py')",
     """    K=A.parent/'s1_directed_split_20261226'
    assert sha(K/'records/targets.json')=='4f03c1c7a46de0f10c5ff48c0edac7b58691a7c627f6bade5a8d20f61a7ce1e9'
    overlay=read(K/'records/overlay.json')['candidate']
    for k,h in overlay['files'].items():assert sha(Path(overlay['folder'])/k)==h
    shutil.copyfile(K/'median_depth.py',r/'code/median_depth.py')
    assert sha(r/'code/median_depth.py')==overlay['files']['median_depth.py']
    shutil.copyfile(A/'compact_io.py',r/'code/compact_io.py')
    assert sha(A/'compact_io.py')==read(A/'records/loader.json')['adapter']"""),
    ("from free_space import visibility_term","from median_depth import add_median_depth"),
    ("            if not historical_front(cam):loss=loss+visibility_term(b,p,cam,stats)","            routed=add_median_depth(p,cam,routed,stats,b)"),
    ("    path.write_text(modified)",'''    assert modified==(Path(overlay['folder'])/'train.py').read_text()
    modified=modified.replace('class NativeStatic(', 'import compact_io\\ncompact_io.install()\\nclass NativeStatic(')
    path.write_text(modified)'''),
    ("['code/free_space.py','code/road_masks.py'","['code/compact_io.py','code/median_depth.py','code/road_masks.py'"),
    ("[A/'records/rays.json',A/'free_space.py',A/'prepare_rays.py',A/'export_extra.py'",
     "[K/'records/targets.json',K/'median_depth.py',A/'compact_io.py',A/'export_extra.py'")])
meta={}
for f in ('four.py','support_pair.py'):
    p=A/f
    # Preserve downstream reading semantics of the original paired tool while naming the method correctly.
    p.write_text(p.read_text().replace("'visibility'","'median'").replace(' # legacy result field denotes the median-only candidate',''))
for f in A.glob('*.py'):
    compile(f.read_text(),str(f),'exec')
    meta[f.name]=sha(f)
(A/'records/sources.json').write_text(json.dumps(meta,indent=1)+'\n')

