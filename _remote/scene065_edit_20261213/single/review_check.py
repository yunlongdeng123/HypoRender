"""Re-decode every currently referenced clip on the review machine."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json
import shutil
import subprocess
from media import decode, sha
from receive import PAGE
from pull_review import write

def main(complete):
    folder=PAGE/'single'
    checks=folder/'checks'
    ffmpeg=Path(shutil.which('ffmpeg')).resolve(strict=True)
    docs=['manifest']+(['profiles'] if (checks/'profiles.json').exists() else [])
    manifest={name:json.loads((checks/(name+'.json')).read_bytes()) for name in docs}
    unique={item['path']:item for d in manifest.values() for item in d['files']}
    assert len(unique)==sum(len(d['files']) for d in manifest.values())
    for name,case in manifest['manifest']['cases'].items():
        for method,videos in case['videos'].items():
            for cam,sample in videos.items():
                item=unique[sample['path']]
                assert all(sample[k]==v for k,v in item.items())
                assert item['fps']==10 and item['raw_start']==0
    def one(record):
        p=folder/'media'/record['path']
        assert p.stat().st_size==record['bytes'] and sha(p)==record['sha256']
        assert not complete or record['frames']==199
        result=decode(ffmpeg,p,record['frames'])
        return dict(path=record['path'],frames=record['frames'],sha256=record['sha256'],
                    local_rgb_hash=result,decoder_matches=result==record['decoded_rgb_sequence_sha256'])
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows=list(pool.map(one,unique.values()))
    audit=dict(decoder=subprocess.check_output([ffmpeg,'-version'],text=True).splitlines()[0].split()[2],
               manifest_sha256={name:sha(checks/(name+'.json')) for name in docs},
               clips=len(rows),frames=sum(r['frames'] for r in rows),duration_hz=10,
               matching_rgb=sum(r['decoder_matches'] for r in rows),
               bytes=sum(r['bytes'] for r in unique.values()),rows=rows)
    if complete:
        assert len(docs)==2 and all(w['videos']['recam']['front']['frames']==199
                                    for w in manifest['manifest']['cases'].values())
        write(checks/'review_decode.json',audit)
    print(json.dumps({k:v for k,v in audit.items() if k!='rows'}))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--complete',action='store_true')
    main(p.parse_args().complete)
