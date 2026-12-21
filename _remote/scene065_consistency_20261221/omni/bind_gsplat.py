"""Bind the verified original gsplat module under the package's csrc entry."""
import hashlib
import importlib.util
import os
import sys
from pathlib import Path
from importlib.metadata import version
import torch
import gsplat

if torch.__version__ != '2.2.2+cu118' or version('gsplat') != '1.3.0':
    raise RuntimeError('gsplat binary needs the archived torch and gsplat releases')
binary=Path(os.environ['OMNI_ROOT'])/'legacy_deps/torch_extensions/gsplat_cuda/gsplat_cuda.so'
sha256=hashlib.sha256(binary.read_bytes()).hexdigest()
if sha256!='3f13b4c5d26899a10e9079d31813f501d27243df8ca87b822bc663a7bfe9a151':
    raise RuntimeError('Unexpected gsplat binary')
if 'gsplat_cuda' in sys.modules:
    mod=sys.modules['gsplat_cuda']
    if Path(mod.__file__).resolve()!=binary.resolve():
        raise RuntimeError('gsplat_cuda already bound to a different file')
else:
    spec=importlib.util.spec_from_file_location('gsplat_cuda',binary)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sys.modules['gsplat_cuda']=mod
gsplat.csrc=mod
from gsplat.cuda import _backend
if _backend._C is not mod:
    raise RuntimeError('gsplat did not select the verified extension')
