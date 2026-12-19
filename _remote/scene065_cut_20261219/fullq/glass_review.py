"""Make a small raw095 audit sheet on the compute host. No model or image tensors are exported."""
from pathlib import Path
import json
from PIL import Image,ImageDraw

D=Path(__file__).resolve().parent
audit=Image.new('RGB',(4*384,4*288),(10,16,24))
draw=ImageDraw.Draw(audit)
for k,(case,ref) in enumerate([('fixed','a17_fixed.png'),('pe','a17_fixed.png'),('anchor','a17_upper_reference.png'),('glass','glass.png')]):
    root=D/case
    rec=json.loads((root/'raw095.json').read_bytes())
    item=next(r for r in json.loads((root/'summary.json').read_bytes())['outputs'] if r['raw']==95)
    for j,(title,path) in enumerate([('Target',root/'raw095.png'),('Appearance',root/ref),('Generated',root/'groups/C/a17/raw095.png'),('Composed' if item['applied'] else 'Rejected',Path(item['path']))]):
        x,y=j*384,k*288
        with Image.open(path) as f:
            rgb=f.convert('RGB')
            if j==3: rgb=rgb.crop(rec['crop'])
            audit.paste(rgb.resize((378,252),Image.Resampling.LANCZOS),(x,y+24))
        draw.text((x+4,y+4),f'{case} / raw095 / {title}',(224,239,255))
audit.save(D/'glass/audit.jpg',quality=94)

