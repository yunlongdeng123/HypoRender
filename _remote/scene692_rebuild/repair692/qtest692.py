"""CPU fixture for Qwen image state recovery, layout rollback, resume and ReCam I/O."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from PIL import Image
import os
import numpy as np
import qwen692 as q
import qbind692 as b
import qengine692 as eng
import recam692 as rec

os.environ['CUDA_VISIBLE_DEVICES']=''


def rejects(fn):
    try:
        fn()
    except (ValueError,RuntimeError):
        return
    raise AssertionError('Corrupt input accepted')


class Fixture:
    calls=0
    mismatch=False
    use=True

    def __init__(self,timesteps):
        assert len(timesteps)==8

    def call(self,src,attempt,identity,mode,restore=None):
        Fixture.calls+=1
        native=b.rgb(src)
        state=dict(identity=identity,source=src,seed=42,steps=8,vae=eng.vae_digest(native),generator=[0,1])
        path=attempt/'input.json'
        if restore:
            assert b.read(restore['input_path'])==state
        b.save(path,state)
        x=np.array(native.convert('RGBA'))
        x[0,1,2]=12 if not (self.mismatch and mode=='layout') else 14
        image=Image.fromarray(x)
        return dict(raw=src['raw'],camera=src['camera'],native_sha256=src['sha256'],identity=identity,
            input_path=str(path),input_sha256=b.sha(path),cold_restore=restore is not None,
            mode=mode,trial=dict(use=self.use),steps=8,wall_s=77.,cuda_s=77.,peak_reserved=1,
            times=dict(dit=[7.]*8,text=[7.],encode=[7.],decode=[7.]),**eng.record(attempt,image,native))


def trial(mismatch,use):
    Fixture.calls=0
    Fixture.mismatch=mismatch
    Fixture.use=use
    with TemporaryDirectory(dir=b.STATE) as td,ExitStack() as s:
        base=Path(td)
        native=base/'native'
        pairs=b.PAIRS[:9]
        for module,names in [(q,dict(ROOT=base,STATE=base/'store',OUT=base/'qwen',NATIVE=native,
                                     PAIRS=pairs,Engine=Fixture)),(b,dict(PAIRS=pairs,NATIVE=native)),
                              (rec,dict(HOME=base))]:
            for name,val in names.items():
                s.enter_context(patch.object(module,name,val))
        for filename in [*q.CODE,'recam692.py']:
            (base/filename).symlink_to(b.ROOT/filename)
        rows=[]
        for i,(c,n) in enumerate(pairs):
            p=native/str(c)/('%03d.png'%n)
            p.parent.mkdir(parents=True,exist_ok=True)
            im=Image.new('RGB',b.SIZE,(40,c,25+i))
            im.save(p)
            rows.append(dict(camera=c,raw=n,path=str(p),sha256=b.sha(p),rgb_sha256=b.digest(im.tobytes())))
        manifest=native/'manifest.json'
        b.save(manifest,dict(rows=rows[:-1]+[rows[0]]))
        rejects(b.inputs)
        b.save(manifest,dict(rows=rows),mutable=True)
        h,src=b.inputs()
        rejects(lambda:b.rgb({**src[0],'sha256':'bad'}))
        assert src==rows
        args=dict(binding='isolated',version=dict(native_manifest=h,code=q.code()),
                  device=dict(gpu='fixture',boot='fixture'),timesteps=b.SIGMAS)
        expects='layout' if use and not mismatch else 'original'
        q.initial(args,rows)
        instance=q.Run(args,rows)
        with s_if_mocked(mismatch or not use):
            smoke=instance.engineering()
        assert smoke['mode']==expects and smoke['cold_rgb_and_rgba_equal']
        assert not (base/'qwen/manifest.json').exists()
        run=q.Run(args,rows)
        run.frame('formal',0,expects)
        calls=Fixture.calls
        q.Run(args,rows).formal()
        assert Fixture.calls==calls+len(pairs)-1
        result=base/'qwen/manifest.json'
        doc=b.read(result)
        assert len(doc['rows'])==len(pairs)
        with patch.object(rec,'COUNT',3):
            index=rec.source_index(doc,'qwen')
            assert len(index)==len(pairs)
            assert all(index[c,n]['native_sha256']==rows[i]['sha256'] for i,(c,n) in enumerate(pairs))
        calls=Fixture.calls
        q.Run(args,rows).formal()
        assert Fixture.calls==calls
        entry=run.root/'formal/0000/complete.json'
        bad=b.read(entry)
        bad['entry']['camera']=2
        b.save(entry,bad,mutable=True)
        rejects(lambda:q.Run(args,rows).formal())
        return dict(mode=expects,forced_mismatch=mismatch,fixture_calls=Fixture.calls,frames=len(src),
                    retained_after_resume=True,corruption_rejected=True)


def s_if_mocked(skip):
    if not skip:
        return ExitStack()
    def simulate(entry,path):
        return dict(source_sha256=b.read(entry)['sha256'],condition_sha256=b.read(path)['sha256'])
    return patch.object(q,'handoff',simulate)


def verify_patch_bytes():
    import torch
    class Tick:
        def __init__(self,**kw):
            pass
        def synchronize(self):
            pass
        def record(self):
            pass
        def elapsed_time(self,end):
            return 1.
    x=torch.zeros((3,3,2,16,16),dtype=torch.bfloat16)
    w=torch.zeros((5,3,2,16,16),dtype=torch.bfloat16)
    def project(a,weight,bias):
        fast=a.is_contiguous(memory_format=torch.channels_last_3d)
        layout=torch.channels_last_3d if fast else torch.contiguous_format
        result=torch.empty((3,5,1,1,1),dtype=torch.bfloat16,memory_format=layout)
        assert not fast or result.stride()[-1]>1
        return result.fill_(float(fast and bias))
    with patch.object(torch.cuda,'Event',Tick):
        for change in [True,False]:
            _,trial=eng.patch_trial(torch,project,x,w,change)
            assert trial['equal']==(not change)
            assert (trial['reference']==trial['candidate'])==(not change)
    assert not torch.cuda.is_initialized()


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run with checks')
    b.STATE.mkdir(exist_ok=True)
    verify_patch_bytes()
    results=[trial(False,True),trial(True,True),trial(False,False)]
    report=dict(verified=True,script=b.sha(__file__),input_check=b.sha(q.CHECK),code=q.code(),
                kind='CPU fixture, no generation',gpu_calls=0,real_recam_preprocess=True,patch_layout_byte_test=True,
                cases=results)
    b.save(b.ROOT/'qwen_test.json',report,mutable=True)
    print('QWEN_CPU_TEST',results)
