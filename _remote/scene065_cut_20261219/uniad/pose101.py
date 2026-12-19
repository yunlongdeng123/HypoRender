"""Use the official v1.0.1 stage-2 checkpoint paired with dim=1 temporal cumsum."""
import serve
from pose import PoseAgent

def activate():
    serve.WEIGHT='0ad0c2f5dc9788a41c313305779ea49346aeb742d1f6bb5ad25c46f9beffc990'
    serve.CK=serve.U/'u101.pth'
    assert serve.sha(serve.ROOT/'projects/mmdet3d_plugin/uniad/dense_heads/planning_head.py') == 'dfe18db4cd8c89808f22d3bfc3db4d2dd544c465bfb8d71b10c489459041b459'
    assert serve.sha(serve.ROOT/'projects/configs/stage2_e2e/base_e2e.py') == 'da05b3fe7d929fbd7e48dd85dbda9fa2278181a52cfbe411b60e570bae2b9d2c'
    serve.Agent=PoseAgent

if __name__=='__main__':
    activate()
    serve.main()
