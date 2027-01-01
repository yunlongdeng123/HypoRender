"""Build the standalone native crop viewer from near.py outputs."""
from pathlib import Path
from PIL import Image
import hashlib,json,sys
p=Path(sys.argv[1]).resolve()
src=Path(__file__).resolve().parent
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
data=(p/'cases.json').read_text('utf-8')
q=json.loads(data)
assert q['source']==sha(src/'near.py')
assert q['order']==['real','G10','F20','Omni40']
assert len(q['cases'])==5 and [c['raw'] for c in q['cases']]==[23,172,58,40,79]
assert q['total']['F20']['gray']==38539 and q['total']['F20']['pixels']==8582720
assert [round(q['total'][z]['gray_pct'],3) for z in q['order'][1:]]==[.872,.449,.046]
if (p.parent/'summary.json').exists():assert q['summary']==sha(p.parent/'summary.json')
for c in q['cases']:
    assert len(c['full'])==c['counts']['F20']
    for f,h in c['hashes'].items():assert (p/f).resolve().parent==p and sha(p/f)==h
    x,y,w,h=c['xywh']
    assert c['points']['F20']==[(u//960-y)*w+u%960-x for u in c['full'] if x<=u%960<x+w and y<=u//960<y+h]
    if c['points']['F20']:
        with Image.open(p/c['crop']) as im:
            def level(j):
                values=[im.getpixel((u%w+j*w,u//w)) for u in c['points']['F20']]
                return round(sum(.299*r+.587*g+.114*b for r,g,b in values)/len(values),1)
            c['levels']=[level(0),level(2)]
data=json.dumps(q,separators=(',',':'),sort_keys=True)
page=(src/'view.html').read_text('utf-8')
assert page.count('__DATA__')==1
(p/'index.html').write_bytes(page.replace('__DATA__',data.strip()).encode())
print(sha(p/'index.html'))
