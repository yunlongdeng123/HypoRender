"""Strict model-only load. Never import optimizer state or initialize from ImageNet."""
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
from types import SimpleNamespace
from unittest.mock import patch

D = Path(__file__).resolve().parent
J = D.parents[1]
sys.path[:0] = [str(D/'deps'), str(D/'official'), str(J)]
os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('MPLCONFIGDIR',str(D/'mpl'))
import numpy as np
import torch
import matplotlib.pyplot as plt
from efficientnet_pytorch import EfficientNet
if 'seaborn-whitegrid' not in plt.style.library:
    plt.style.library['seaborn-whitegrid'] = plt.style.library['seaborn-v0_8-whitegrid']
np.int = int  # upstream encoder, numpy >=1.24
from stp3.models.stp3 import STP3

CKPT = D/'STP3_plan.ckpt'
WEIGHT = '62de2739211dd0d591d125440db7969488b2304ae58531594f60fa47f7e424bd'
REV = '69aabefd2610951d9e34238142776ed2228673be'
ARCHIVE = '4f61cb7b1cd3b5db91273750e3cb44c6ec8e440382cc1a987ae208580dc0c9f0'
def sha(p):
    digest=hashlib.sha256()
    with p.open('rb') as src:
        for b in iter(lambda:src.read(1<<20),b''):
            digest.update(b)
    return digest.hexdigest()

def check(ok,msg):
    if not ok:
        raise ValueError(msg)

def rss():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,1)

class IgnoredCheckpointCallback:
    pass

def namespace(o):
    return SimpleNamespace(**{k:namespace(v) for k,v in o.items()}) if isinstance(o,dict) else o

def load_model(device='cpu'):
    check(sha(CKPT)==WEIGHT and sha(D/'upstream.tgz')==ARCHIVE,'official source or checkpoint')
    with torch.serialization.safe_globals([(IgnoredCheckpointCallback,
            'pytorch_lightning.callbacks.model_checkpoint.ModelCheckpoint')]):
        data = torch.load(CKPT, map_location='cpu', weights_only=True, mmap=True)
    cfg=namespace(data['hyper_parameters'])
    check(cfg.DATASET.NAME=='nuscenes' and cfg.PLANNING.ENABLED and cfg.TIME_RECEPTIVE_FIELD==3,'config')
    weights={k[6:]:v for k,v in data['state_dict'].items() if k.startswith('model.')}
    # The released model checkpoint includes all EfficientNet parameters.
    with patch.object(EfficientNet,'from_pretrained',side_effect=EfficientNet.from_name):
        model=STP3(cfg)
    # Original trainer.py registers these scalar loss weights on model, not trainer.
    for name in ('segmentation','pedestrian','hdmap','depths','planning'):
        model.register_parameter(name+'_weight',torch.nn.Parameter(torch.tensor(0.)))
    model.load_state_dict(weights,strict=True,assign=True)
    model.requires_grad_(False).eval()
    receipt=dict(checkpoint=WEIGHT,revision=REV,torch=torch.__version__,
                 model_state_entries=len(weights),parameters=sum(p.numel() for p in model.parameters()),
                 non_model_entries=len(data['state_dict'])-len(weights),strict=True,
                 image=vars(cfg.IMAGE),lift=vars(cfg.LIFT),rss_MiB=rss())
    return model.to(device), receipt

if __name__=='__main__':
    print(json.dumps(load_model()[1]))
