"""The extra diagnostics have no optimizer and never feed training."""
from pathlib import Path
import sys,json,hashlib
A=Path(__file__).resolve().parent
def run(b,root,checkpoint):
    sys.path.append(str(A.parent/'s1_a3_visibility_20261225'))
    import probe,anchor
    prep=anchor.read(anchor.REC/'pre.json')
    manifest={(row['raw'],row['camera']):row for row in anchor.read(anchor.ROOT/'job/holdout/manifest.json')['views']}
    out=root/'audit'
    out.mkdir()
    results={}
    for i,k in anchor.pairs('probe'):
        results[f'{i:03}_{k}']=probe.export(b,i,k,'probe',out,prep,manifest)
    anchor.save(out/'complete.json',dict(tag='audit',source=anchor.sha(Path(probe.__file__)),
        inputs=anchor.sha(anchor.REC/'pre.json'),checkpoint=checkpoint,views=results))
    # Query generation is an engineering check. The training job is already complete.
    sys.path.insert(0,str(A/'teacher/query'))
    try:
        from view_query import export_query
        export_query(b,root/'query',raw=77,checkpoint_sha256=checkpoint)
    except Exception:
        import traceback
        (root/'query_error.txt').write_text(traceback.format_exc())

