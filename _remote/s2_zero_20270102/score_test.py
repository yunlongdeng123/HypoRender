"""CPU tests of scoring, never write simulated images to the prediction directory."""
import sys, json, tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import prepare as p
from prepare import np, cv2, h
def reject(fn):
    try:fn()
    except (AssertionError,ValueError,FileNotFoundError,RuntimeError):return
    raise RuntimeError('negative test accepted')
def exercise():
    rec=p.prepare(True)
    proof=(p.HERE/'preflight.json').read_bytes()
    for case in rec['cases']:
        name=case['id']
        expected=p.score(case,None)
        reject(lambda:p.check_generation(case,p.IN))
        with tempfile.TemporaryDirectory(dir=p.IN.parent) as d:
            root=Path(d)/'keep'
            dest=root/name;dest.mkdir(parents=True)
            files={}
            x,y,w,ht=json.loads(proof)['conditions'][name]['rect']
            for i,f in enumerate(case['frames']):
                pic=cv2.imread(str(p.IN/f['rgb']))
                m=cv2.imread(str(p.IN/f['mask']),0)>0
                pic[m]=255-pic[m]
                for suffix,arr in [('',pic),('_proposal',pic[y:y+ht,x:x+w])]:
                    key=f'{i:03}{suffix}.png'
                    assert cv2.imwrite(str(dest/key),arr)
                    files[key]=h.digest((dest/key).read_bytes())
            ticket=dest/'receipt.json'
            ticket.write_bytes(p.encode(dict(case=name,mode='keep',seed=20270102,proof=h.digest(proof),
                                             peak=1,seconds=1,files=files)))
            p.check_generation(case,root)
            actual=p.score(case,root)
            assert actual['counts']['edited_pixels']==expected['counts']['pixels']
            assert (actual['masked_mae']['output'] is None)==(expected['counts']['tested']==0)
            at=np.argwhere(~m)[0]
            pic[tuple(at)]^=1
            assert cv2.imwrite(str(dest/f'{i:03}.png'),pic)
            reject(lambda:p.check_generation(case,root))
            reject(lambda:p.score(case,root))
            print('PASS',name,expected['counts']['tested'])
if __name__=='__main__':
    assert __debug__ and sys.flags.isolated
    cv2.setNumThreads(1);cv2.ocl.setUseOpenCL(False)
    exercise()
    p.use_visibility_controls()
    exercise()
