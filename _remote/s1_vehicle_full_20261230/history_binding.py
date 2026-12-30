"""Compatibility only for frozen diagnostic inputs, never for training."""
from pathlib import Path
import hashlib,json
HERE=Path(__file__).resolve().parent
LOCK=Path('/root/autodl-tmp/_wsjob')/HERE.name/'bound.json'
def verify_read_only(current):
    data=LOCK.read_bytes()
    saved=json.loads(data)
    if saved==current:return
    # Accept exactly the audited guard change. Any additional change invalidates the binding.
    path=str(HERE/'child597.py')
    if (hashlib.sha256(data).hexdigest()!='cbb318544a6fb5d52bf73e60a56ff4fb69f97104dd9e404eb26fcb94616e0a5e'
            or saved['files'][path]!='d4dc4df360ff59011a9df1ffb83b98681cd873a803b7bbcca3d52da5e2d62a17'
            or current['files'][path]!='df2395cbb3a55a94fafce73584361f76bd017098250b4849b076c03602c5ae88'):
        raise RuntimeError('Unexpected historical worker or data binding')
    saved['files'][path]=current['files'][path]
    if saved!=current:raise RuntimeError('Other historical input changed')
