"""Audit composite and actual a17 inference canvases, no new model calls."""
from pathlib import Path
from PIL import Image, ImageDraw
import json,sys
D=Path(__file__).resolve().parent
folder=D/sys.argv[1]
items=json.loads((folder/'summary.json').read_bytes())['outputs']
canvas=Image.new('RGB',(360*4,276*len(items)),(10,16,24))
draw=ImageDraw.Draw(canvas)
for k,item in enumerate(items):
    i=item['raw']
    stem='raw%03d'%i
    rec=json.loads((folder/(stem+'.json')).read_bytes())
    y=k*276
    reference='a17_fixed.png' if folder.name!='anchor' else ('a17_upper_reference.png' if item['clipped'] else 'a17_reference.png')
    for j,(title,path,full) in enumerate([('35K',folder/(stem+'.png'),False),
              ('raw010 reference',folder/reference,False),
              ('8-step result',folder/'groups/C/a17'/(stem+'.png'),False),
              ('source to check' if item['applied'] else 'REJECTED - source unchanged',item['path'],True)]):
        x=360*j
        with Image.open(path) as f:
            im=f.convert('RGB')
            if full: im=im.crop(rec['crop'])
            canvas.paste(im.resize((354,236),Image.Resampling.LANCZOS),(x,y+26))
        draw.text((x+4,y+6),stem+' / '+title,(220,236,250))
canvas.save(folder/'audit.jpg',quality=94)

