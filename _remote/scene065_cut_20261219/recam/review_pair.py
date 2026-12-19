"""Create the local review sheet from identical vehicle crops and a small immutable ledger."""
from guided import J,R,L
from world import h,read,write
from PIL import Image,ImageDraw
from pathlib import Path
import sys

def collect(name):
    assert name.isidentifier()
    folder=R/name
    runs=sorted(folder.glob('end[0-9][0-9][0-9]'))
    assert runs
    board=Image.new('RGB',(4*370,len(runs)*263),(10,16,23))
    paint=ImageDraw.Draw(board)
    reports=[]
    for j,d in enumerate(runs):
        ts=int(d.name[-3:])
        raw=f'raw{ts:03}'
        proofs={key:read(d/key/'receipt.json') for key in ('control','source')}
        a,b=proofs.values()
        assert a['inputs'][0]['condition']==b['inputs'][0]['condition']
        assert a['code']==b['code']==h((R/'guided.py').read_bytes())
        assert a['variant']==b['variant'] and len(a['inputs'])==len(b['inputs'])==1
        p=J/'fullq'/b['variant']
        record=read(p/(raw+'.json'))
        assert record['receipt_sha256']==a['inputs'][0]['sensor']==b['inputs'][0]['sensor']
        variants=[(L/raw/'front.png','35K + road cleanup',a['inputs'][0]['source']),
               (p/'completed'/raw/'front.png','PE + Qwen 8',b['inputs'][0]['source']),
               (d/'control'/(raw+'.png'),'ReCam control',a['outputs'][0]['sha256']),
               (d/'source'/(raw+'.png'),'PE + Qwen 8 + ReCam',b['outputs'][0]['sha256'])]
        for i,(file,title,sha) in enumerate(variants):
            assert h(file.read_bytes())==sha
            x,y=370*i,263*j
            paint.text((x+7,y+5),raw+'   /   '+title,fill=(135,224,214) if i==3 else (214,225,240))
            with Image.open(file) as img:
                board.paste(img.crop(record['crop']).resize((360,240),Image.Resampling.LANCZOS),(x+5,y+21))
        reports.append(proofs)
    board.save(folder/'comparison.jpg',quality=95)
    m=J/'mvcheck'/('guided_'+name)/'metrics.json'
    metrics=read(m)
    write(folder/'paired.json',dict(runs=reports,comparison=h((folder/'comparison.jpg').read_bytes()),
            audit=h(m.read_bytes()),depth_summary=metrics['depth_summary'],outcomes=metrics['paired_delta'],
            summaries=metrics['summary'],engineering_rejection=a['grid']!=121,live_actions=0))
if __name__=='__main__':collect(sys.argv[1])
