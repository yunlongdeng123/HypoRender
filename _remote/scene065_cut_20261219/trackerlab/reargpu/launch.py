"""Launch the pinned preflight with a per-child allocator limit and isolated trace directory."""
import argparse
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import preflight as p


def launch():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', required=True, choices=['uniad'])
    parser.add_argument('--rear', action='store_true')
    parser.add_argument('--arm', choices=['actual','clean'],default='actual')
    args = parser.parse_args()
    assert (args.rear, args.arm) in [(True,'actual'),(False,'clean')]
    run0 = p.sp.run
    dump0 = p.dump
    def worker(cmd,*a,**kw):
        if isinstance(cmd,list) and cmd[:2]==[str(p.U/'venv/bin/python'), '-Bu']:
            assert cmd[2] in (str(p.D/'rear_attention.py'), str(p.U/'pose101.py'))
            mode = cmd[-1] if cmd[2].endswith('rear_attention.py') else 'clean'
            assert mode in ('control','no_rear','clean')
            cmd = cmd[:2] + [str(HERE/'worker.py'), mode]
            print('UniAD', mode, flush=True)
        return run0(cmd,*a,**kw)
    def output(path, data):
        # Keep original preflight output for the shared benchmark. The derived
        # aggregate is isolated to avoid races with other active model pilots.
        dump0(HERE/path.name if path.name=='scores_gpu.json' else path, data)
    p.sp.run = worker
    p.dump = output
    p.pilot(args)
    print('PASS',args)


if __name__=='__main__':
    launch()
