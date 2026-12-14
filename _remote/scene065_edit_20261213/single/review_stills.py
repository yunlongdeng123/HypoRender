"""Reduced proof images. Raw predictions and tensors remain on the inference host."""
from pathlib import Path
import argparse,json,shutil
import numpy as np
from PIL import Image
from transfer import load_anchors
from road_c import key,read,save,sha,q

def build(root):
    out=root/'evidence'
    out.mkdir(parents=True,exist_ok=True)
    origin=root/'native/a7_delete/front'
    doc=read(origin/'complete.json')
    processed=root/'outputs/a7_delete/candidate/front'
    result=read(processed/'complete.json')
    anchors,_=load_anchors([root/'qprobe'],origin,doc['rows'])
    proof=read(root/'qprobe/complete.json')
    assert proof['checkpoint']==doc['checkpoint']==q.SHA and sorted(anchors)==(result.get('anchor_raws') or read(root/'selected.json')['anchor_raws'])
    if 'summary' in result:
        assert result['summary']['protected_changes']==result['summary']['outside_support_changes']==0
    else:
        assert read(root/'selected.json')['selected']==sha(processed/'complete.json')
    items,examples=[],[]
    for i,data in sorted(anchors.items()):
        row=doc['rows'][i]
        frame=result['rows'][i]
        name=key(i)
        assert row['raw']==frame['raw']==i
        example={'raw':i}
        files={k:origin/name/(k+'.png') for k in ('base','native','static')}
        files.update(full=root/'qprobe/frames'/(name+'.png'),candidate=Path(frame['path']),prediction=None)
        for k,p in files.items():
            rel=name+'_'+k+'.png'
            dst=out/rel
            if p is None:
                rgb=np.rint(data['clean']).clip(0,255).astype('uint8')
                Image.fromarray(rgb).save(dst)
            else:
                expected=(frame['sha256'] if k=='candidate' else next(v['sha256'] for v in proof['rows'] if v['raw']==i)
                          if k=='full' else row['files'][p.name])
                assert sha(p)==expected
                shutil.copyfile(p,dst)
                assert sha(dst)==expected
            with Image.open(dst) as im:
                assert im.size==(480,320) and im.mode=='RGB'
                im.load()
            items.append(dict(path=rel,bytes=dst.stat().st_size,sha256=sha(dst)))
            example[k]=rel
        examples.append(example)
    small=dict(anchors=examples,files=items,checkpoint=q.SHA,probe_sha256=sha(root/'qprobe/complete.json'),
               transfer_sha256=sha(processed/'complete.json'),static_preview='native static RGB + BOX(prediction - resized static RGB)')
    save(out/'manifest.json',small)
    print('A7_ANCHORS',len(examples),len(items))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    build(ap.parse_args().root.resolve())
