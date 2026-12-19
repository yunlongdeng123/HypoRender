"""Create a review figure from six selected PNGs, never from MP4 frames.
Pass the local media root containing mv_preview and review.
"""
import json,hashlib,sys
from pathlib import Path
from playwright.sync_api import sync_playwright

d=Path(sys.argv[1]).resolve()
p=d/'mv_preview'
rows={r['raw']:r for r in json.loads(Path(__file__).with_name('policy.json').read_bytes())['rows'] if r['source']=='diff115'}
sha=lambda x: hashlib.sha256(x.read_bytes()).hexdigest()
files={f.name:sha(f) for f in sorted(p.glob('*.png'))}
assert len(files)==6
r=rows[90]['pairs']['front_right']['background']
blocks=['<div class="plot">']
for i in range(60,96,5):
    b=rows[i]['pairs']['front_right']['background']
    blocks.append(f"""<div class="bar">raw{i:03}<div><div style="width:{b['before']*13:.1f}px"></div><div style="width:{b['after']*13:.1f}px"></div></div>
    <small>{b['before']:.1f} → {b['after']:.1f}</small></div>""")
blocks=''.join(blocks)+'</div>'
markup=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><base href="{p.as_uri()}/">
<style>
* {{box-sizing:border-box}}
body{{background:#0c131c;color:#e2ecf4;margin:0;padding:26px 32px 24px;width:1536px;
font:21px/1.45 "Microsoft YaHei UI",sans-serif}}
h2{{margin:0 0 14px;font-size:26px;letter-spacing:.5px}}
h2 small{{float:right;font-weight:400;color:#b3cadf;font-size:21px;line-height:1.8}}
section{{display:flex;justify-content:space-between;margin:0 0 26px}}
article{{background:#152331;padding:0;border-radius:10px;overflow:hidden}}
header{{padding:9px 14px}}
span{{color:#79ead3;float:right;font-weight:600}}
.img{{width:480px;height:320px;position:relative;overflow:hidden}}
.crop{{width:168px}}
img{{position:absolute;top:0;left:0}}
.crop img{{width:1920px;left:-1752px;top:-288px}}
.side img{{left:0;top:-268px}}
.bar{{display:flex;align-items:center;gap:10px;height:38px;font:19px Consolas}}
.bar>div{{width:185px}}
.bar>div>div{{height:7px;background:#a1bad0;border-radius:1px}}
.bar>div>div+div{{margin-top:3px;background:#79ead3}}
.bar small{{font-size:18px}}
.plot{{width:424px;background:#101d2c;height:320px;padding:8px 16px}}
i{{position:absolute;border:2px solid #79ead3}}
.box{{border:2px dashed #ffc060}}
footer{{font-size:19px;color:#abbfd1}}
</style>
<h2>raw090　正前与右前的共视区　<small>背景块平均绝对误差　{r['before']:.2f} → {r['after']:.2f}　·　{r['n']:,} 个匹配</small></h2>
<section>
<article><header>正前　<span>UniAD 实际输入</span></header><div class="img"><img src="raw090.png"><i style="left:438px;top:72px;width:42px;height:80px"></i></div></article>
<article><header>正前　修复前</header><div class="img crop"><img src="raw090.png"></div></article>
<article><header>正前<span>修复后</span></header><div class="img crop"><img src="after.png"></div></article>
<article><header>右前　同帧</header><div class="img crop side"><img src="right.png"></div></article>
<article><header>正前和右前的误差　<span>修复前 → 修复后</span></header>{blocks}</article>
</section>
<h2>a17 接近时的正前视　<small>百分比表示三维车框投影落入画面的面积比例</small></h2>
<section>"""
for i in (75,85,95):
    t=rows[i]['target']['front']
    x,y,u,v=t['box']
    markup+=f"""<article><header>raw{i:03}　<span>{t['projected_fraction']:.2%}</span></header>
    <div class="img"><img src="raw{i:03}.png"><i class="box" style="left:{x}px;top:{y}px;width:{u-x}px;height:{v-y}px"></i></div></article>"""
markup+="""
</section>
<footer>橙色虚线为 35K 中 a17 归属像素的外接框。左右前视均未覆盖 a17，重叠区修复保留所有车辆框内像素。修复结果未送入本次 UniAD。</footer>"""
with sync_playwright() as pw:
    browser=pw.chromium.launch(channel='chrome',headless=True)
    page=browser.new_page(viewport=dict(width=1536,height=900))
    f=p/'index.html'
    f.write_text(markup,encoding='utf-8')
    page.goto(f.as_uri())
    assert page.evaluate('[...document.images].every(x=>x.naturalWidth===480 && x.naturalHeight===320)')
    out=d/'review/cross_view.jpg'
    page.screenshot(path=str(out),full_page=True,quality=95)
    browser.close()
print(json.dumps(dict(source=files,figure=sha(out))))
