"""Refresh the Windows report from an explicit JSON receipt and selected, hashed images."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess


BASE = '/root/autodl-tmp/_wsjob'
PYTHON = '/root/autodl-tmp/envs/drivingeditor/bin/python'
HERE = Path(__file__).resolve().parent
PAGE = HERE.parents[2]/'deliverables/research/scene065_ped31_20261219/articulated'
D = Path('D:/worldsim_artifacts/scene065_ped31_20261219')
DEST = 'yunzhisuan'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(src, rel, checksum):
    path = D/rel
    if path.is_file() and sha(path)==checksum:
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    part=path.with_suffix('.pending')
    subprocess.run(['scp','-q','-o','BatchMode=yes',DEST+':'+src,str(part)],check=True,timeout=90)
    assert part.stat().st_size<2500000 and sha(part)==checksum
    part.replace(path)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--attempt',default='1797700222344123998')
    parser.add_argument('--version',type=int,default=2)
    parser.add_argument('--note')
    args=parser.parse_args()
    assert args.attempt.isdecimal() and args.version>0
    src=f'{BASE}/scene065_articulated_prep_r{args.version}'
    run=f'{BASE}/scene065_articulated31_r{args.version}/runs/{args.attempt}'
    packet=subprocess.check_output(['ssh','-o','BatchMode=yes',DEST,
        f'{PYTHON} -B {src}/snapshot.py {run}'],timeout=90)
    if len(packet)>2000000:
        raise ValueError('Unexpected receipt size')
    data=json.loads(packet)
    p=data['provenance']
    assert p['snapshot_sha256']==sha(HERE/'snapshot.py')
    assert p['build']['actor']==sha(HERE/'actor.py')
    assert p['attempt']==args.attempt
    for key in ('probe4','probe17','fit4'):
        fetch(f'{src}/{key}/preview.jpg',key+'_preview.jpg',data[key]['preview_sha256'])
    selected=data['review'] or data.get('engineering')
    if selected:
        folder=data['review_folder'] if data['review'] else 'review2k'
        assert folder in ('review2k','key5k','review5k')
        for row in selected['rows']:
            rel=row['preview']
            if not rel:
                continue
            assert re.fullmatch(r'images/[a-z0-9_]+_raw[0-9]{3}_CAM_FRONT(_LEFT|_RIGHT)?\.png',rel)
            local='review5k' if data['review'] else 'review2k'
            fetch(f'{src}/{folder}/{rel}',local+'/'+rel,row['preview_sha256'])
    data['note']=args.note or '31 号行人在 184 个时刻有物理轨迹。113 个时刻拟合到姿态，28 个采用插值，6 个短时沿用邻近姿态。其余 37 个时刻保留物理身份，暂停视觉渲染。'
    script='window.PED31 = '+json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':'))+';\n'
    dest=PAGE/'status.js'
    temp=dest.with_suffix('.pending')
    temp.write_bytes(script.encode('utf8'))
    os.replace(temp,dest)
    print(data['train'],p['attempt'],len(script),sha(dest))


if __name__=='__main__':
    main()
