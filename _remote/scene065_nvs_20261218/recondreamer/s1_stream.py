"""Read-only S1 checkpoint inspection. Only small JSON receipts may leave the server."""
import resource

import gzip,pickle,json,hashlib,collections,struct
from pathlib import Path
import numpy as np

MODEL = "1430ef8bcf1d4791980d3bb15fb8a1225addb8e0a83f9dce46dfb36cecdebc33"
S1 = Path("/root/autodl-tmp/_wsjob/S1_front3_vehicle_box_only_20261210")
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for block in iter(lambda:f.read(2**20),b""):h.update(block)
    return h.hexdigest()

def require(b,label):
    if not b:raise ValueError(label)

class Ignore:
    def __init__(self,*args):pass
    def __setstate__(self,state):pass
Tensor=collections.namedtuple('Tensor','key size stride')
class Meta(pickle.Unpickler):
    """Read tensor descriptors only for this pinned legacy S1 checkpoint."""
    def __init__(self,f):
        super().__init__(f)
        self.blocks={}
    def find_class(self,a,b):
        if a=='torch' and b in ['BoolStorage','LongStorage','FloatStorage','ByteStorage']:return b
        if a=='torch._utils' and b=='_rebuild_tensor_v2':return self.tensor
        if a=='collections' and b=='OrderedDict':return collections.OrderedDict
        if (a,b) in (('_codecs','encode'),('numpy','ndarray'),('numpy','dtype'),
                      ('numpy.core.multiarray','_reconstruct'),('numpy.core.multiarray','scalar')):
            return Ignore
        raise ValueError((a,b))
    def tensor(self,key,offset,size,stride,*args):
        require(offset==0,'unexpected slice')
        return Tensor(key,size,stride)
    def persistent_load(self,pid):
        kind,storage,key,where,n,view=pid
        require(kind=='storage' and view is None and where=='cpu','not a CPU tensor')
        self.blocks[key]=(n,storage)
        return key
def read_header(f):
    for _ in range(3):Meta(f).load()
    decoder=Meta(f)
    obj=decoder.load()
    order=Meta(f).load()
    require(set(decoder.blocks)==set(order),'storage index')
    return obj,order,decoder.blocks

JOB = S1.parent
ROOT = JOB/"scene065_edit_20261213/metric"
DATA = JOB/"hugsim_alignment_20261206/data"
OFFICIAL = "https://github.com/GigaAI-research/ReconDreamer-Plus/tree/1bebb1b5e6da5d500df5859e0952037790b583b2"

def load_json(path):
    return json.loads(path.read_bytes())

def load_tensors():
    selected=load_json(S1/"extension40/selected.json")
    p=Path(selected["checkpoint"]).resolve(strict=True)
    require((S1/"runs") in p.parents and selected["step"]==35000 and
            selected["sha256"]==MODEL==digest(p),"unapproved S1 checkpoint")
    with gzip.open(p,"rb") as f:
        record,order,blocks=read_header(f)
        require(record['step']==35000 and record['method']=='SH' and not record['counters']['smoke'],"S1 step")
        tensors=dict(xyz=record['static'][1], actor=record['dynamic'][18],
                     available=record["bank"]["available"],receiver=record["receiver_cache"]["indices"])
        keep={v.key:k for k,v in tensors.items()}
        arrays={}
        dtypes=dict(LongStorage='<i8',FloatStorage='<f4',BoolStorage='?',ByteStorage='u1')
        for key in order:
            n,storage=blocks[key]
            dtype=np.dtype(dtypes[storage])
            count=struct.unpack('<q',f.read(8))[0]
            require(n==count,"bad storage size")
            size=n*dtype.itemsize
            if key not in keep:
                f.seek(size,1)
                continue
            k=keep[key]
            val=np.frombuffer(f.read(size),dtype=dtype).reshape(tensors[k].size)
            require(tuple(v//dtype.itemsize for v in val.strides)==tensors[k].stride,"tensor strides")
            arrays[k]=val
            if len(arrays)==len(keep):break
    require(arrays['xyz'].shape==(1740825,3) and arrays["actor"].shape==(997952,) and
            np.isfinite(arrays['xyz']).all(),"unexpected tensor shapes or values")
    return arrays,float(record["sgcm"]["model_scale"])

def inventory(arrays, scale):
    cfg=load_json(S1/'config_C.json')
    moved=cfg['dynamic_actor_ids']
    a=arrays['actor']
    available=arrays['available']
    require(sorted(np.unique(a).tolist())==sorted(moved) and available.shape==(199,len(moved)),"actor coverage")
    catalog=load_json(ROOT/'candidates.json')
    require(catalog['sha256']=='664f964fa36d5b8b2f97cf8c53d3da4244297551efaaeb8761b271095e896f6d','wrong catalog')
    mapping=load_json(DATA/'actor_mapping.json')
    names={v:k for k,v in catalog['aliases'].items()}
    result={}
    for j,tag in enumerate(moved):
        tid=mapping['owner_to_track'][str(tag)]
        require(mapping['track_to_owner'][tid]==tag,"inconsistent mapping")
        sample=np.flatnonzero(available[:,j])
        result[names[tid]]=dict(gaussians=int(np.count_nonzero(a==tag)),available_count=int(len(sample)),
             available_raw=sample.tolist())
    receivers=arrays["receiver"]
    require(receivers.min()>=0 and receivers.max()<len(arrays["xyz"]),"receiver range")
    return dict(checkpoint=MODEL,model_scale=scale,static_rows=len(arrays["xyz"]),dynamic_rows=len(a),
                shadow_receiver_rows=len(receivers),actor_banks=result,
                scope="S1 35K stored tensor rows and pose availability. Neither visibility nor reconstruction quality.")

if __name__=="__main__":
    counts=inventory(*load_tensors())
    counts['peak_rss_kib_linux']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(counts,indent=1))
