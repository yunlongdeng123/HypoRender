"""Render a standalone offline report. The public copy never includes camera files."""
from pathlib import Path
import hashlib, json, argparse
BASE=Path(__file__).resolve().parent
def build(dest,media):
    data=json.loads((BASE/'cpu/results.json').read_bytes())
    images={}
    if media:
        for raw,expected in data['images'].items():
            f=media/('raw%03d_FRONT.png'%int(raw))
            assert hashlib.sha256(f.read_bytes()).hexdigest()==expected
            images[raw]=f.resolve().as_uri()
    html=(BASE/'viewer.html').read_text(encoding='utf-8')
    root='../../../_remote/'+BASE.name+'/'
    html=html.replace('DATA_SOURCE',json.dumps(data,separators=(',',':'))).replace('CAMERA_PATHS',json.dumps(images)).replace('SRC_DIR/',root)
    if not media: assert 'file:///' not in html
    dest.mkdir(exist_ok=True,parents=True)
    (dest/'index.html').write_bytes(html.encode('utf-8'))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('dest',type=Path)
    ap.add_argument('--media',type=Path)
    a=ap.parse_args()
    build(a.dest,a.media)
