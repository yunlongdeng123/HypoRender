'use strict';
(() => {
const $ = id => document.getElementById(id);
const D = window.REVIEW692, A = D.accepted, S = A.summary;
const names = ['实拍','原生 40K','Qwen','ReCam'], cams = ['正前','左前','右前'];
const stages = ['camera','native','qwen','recam'], order = [1,0,2];
const fmt = (n,k=4) => n == null ? '—' : n.toFixed(k);
const pad = n => String(n).padStart(3,'0'), raw = n => 'raw'+pad(n);
const clamp = (x,a,b) => Math.max(a,Math.min(b,x));
const at = (k,n,c) => D.rows[stages[k]][n*3+c];
const avg = a => a.reduce((x,y)=>x+y,0)/a.length;
const table = (head,rows) => '<thead><tr>'+head.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+
    rows.map(row=>'<tr>'+row.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody>';
const tag = k => '<span class="color'+k+'">'+names[k]+'</span>';
const signed = (d,k) => (d>0?'+':'')+fmt(d,k);
const rows = [1,2,3];
const selects = ['above','below','largeStage'];
for (const id of selects) $(id).innerHTML=names.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');
$('above').value=3; $('below').value=1;
const marks = [[0,'起点'],[24,'左前'],[43,'行人'],[54,'左前'],[94,'近景'],[98,'窗一末'],[99,'窗二首'],[115,'交接'],[118,'交接'],[124,'左前'],[197,'末帧']];
$('marks').innerHTML=marks.map(([n,label])=>'<button data-go="'+n+'">'+pad(n)+' '+label+'</button>').join('')+'<span id="info"></span>';
$('views').innerHTML=[-1,...order].map(c=>'<button data-cam="'+c+'">'+(c===-1?'三目同步':cams[c])+'</button>').join('');
$('summary').innerHTML=table(['版本','PSNR ↑ (dB)','SSIM ↑','行人 MAE ↓','交接区 MAE ↓','帧间 MAE ↓','帧间 P95 ↓'],
    rows.map(k=>{const m=S[stages[k]];return [tag(k),fmt(m.psnr,2),fmt(m.ssim),fmt(m.person),fmt(m.handoff),fmt(m.temporal),fmt(m.temporal95)]}));
$('cameras').innerHTML=table(['视角','PSNR · 原生 / Qwen / ReCam','SSIM · 原生 / Qwen / ReCam','跨视角 MAE · 原生 / ReCam','接缝 · 原生 / ReCam'],
    order.map(c=>[cams[c],...['psnr','ssim'].map(f=>rows.map(k=>fmt(S[stages[k]].cameras[c][f],f==='psnr'?2:3)).join(' / ')),
        c===0?'对应基准':[1,3].map(k=>fmt(S[stages[k]].paired[c-1])).join(' / '),[1,3].map(k=>fmt(S[stages[k]].joins[c])).join(' / ')]));
const checks = {quality:'画质提升',fidelity:'整体保真',cameras:'单摄画质',person:'行人颜色',guard:'行人周边',
    structure:'局部结构',handoff:'行人跨摄交接',multiview:'三目一致性',temporal:'时序稳定性',seam:'双窗接缝'};
$('checks').innerHTML=Object.entries(A.checks).map(([name,pass])=>'<div class="'+(pass?'pass':'')+'">'+checks[name]+'</div>').join('');
$('end').textContent='队列结束　'+new Date(D.completed).toLocaleString('zh-CN',{timeZone:'Asia/Shanghai',hour12:false})+' 北京时间';
const points = [[24,1,'psnr','PSNR',2],[54,1,'ssim','SSIM',3],[99,2,'dt','接缝 MAE',4],
    ...A.person_outliers.map(([n,c])=>[n,c,'roi','行人周边 MAE',4])].sort((a,b)=>a[0]-b[0]);
$('findings').innerHTML=table(['帧号','视角与指标','原生','ReCam','变化'],points.map(([n,c,key,label,dec])=>{
    const a=at(1,n,c)[key], b=at(3,n,c)[key];
    return ['<button data-go="'+n+'" data-focus="'+c+'" data-person="'+Number(key==='roi')+'">'+raw(n)+'</button>',
        cams[c]+' · '+label,fmt(a,dec),fmt(b,dec),'<span class="bad">'+signed(b-a,dec)+'</span>'];
}));

let camera=-1, all=false, ped=false, current=-1, target=0, sheet=null, sequence=0;
let playing=false, timer, deadline=0, largeCam=0, scale=1, px=480, py=320;
let files=null, tileKey='', curveCam=null;
const cache = new Map();
function getFrame(n) {
    if(cache.has(n)) return cache.get(n);
    const pending=(async()=>{
        const fileName=raw(n)+'.jpg';
        let uri='repair_frames/'+fileName;
        if(files){
            const file=files.get(fileName);
            if(!file) throw Error(fileName);
            const hash=await crypto.subtle.digest('SHA-256',await file.arrayBuffer());
            if(Array.from(new Uint8Array(hash),b=>b.toString(16).padStart(2,'0')).join('')!==D.sha[n])
                throw Error('文件校验失败 '+fileName);
            uri=URL.createObjectURL(file);
        }
        const img=new Image();
        try {
            img.src=uri;
            await img.decode();
            if(img.naturalWidth!==2880 || img.naturalHeight!==2560) throw Error('画面尺寸异常');
            return img;
        } finally { if(uri.startsWith('blob:')) URL.revokeObjectURL(uri); }
    })();
    cache.set(n,pending);
    while(cache.size>5) cache.delete(cache.keys().next().value);
    return pending;
}
function pause(){
    clearTimeout(timer);
    playing=false;
    $('play').textContent='▶ 播放';
}
async function seek(n) {
    n=clamp(Math.round(n),0,197);
    const token=++sequence;
    target=n;
    $('seek').value=n;

    try {
        const next=await getFrame(n);
        if(token!==sequence) return;
        current=n;
        sheet=next;
        $('notice').hidden=true;
        $('grid').hidden=false;
        update();
        if(playing){
            if(n===197) pause();
            else {
                for(let j=n+1;j<=Math.min(197,n+2);j++) getFrame(j).catch(()=>{});
                deadline=Math.max(performance.now(),deadline+1000/Number($('rate').value));
                timer=setTimeout(()=>seek(n+1),Math.max(0,deadline-performance.now()));
            }
        }
    } catch(error){
        if(token!==sequence) return;
        console.warn(error);
        pause();
        cache.delete(n);
        sheet=null;
        current=-1;
        $('zoom').close();
        $('notice').hidden=false;
        $('message').textContent='未能读取 '+raw(n)+'。可选择优云 review692/frames 对应的展示图目录。';
        $('grid').hidden=true;
        $('grid').removeAttribute('data-frame');
        $('now').textContent=raw(n)+' · 画面不可用';
        $('caption').textContent=$('info').textContent=$('time').textContent=$('per').innerHTML='';
        $('number').value=pad(n);
    }
}
function jump(n){pause(); seek(n)}
function play(){
    if(playing){ pause(); update(); return; }
    deadline=performance.now();
    playing=true;
    $('play').textContent='Ⅱ 暂停';
    seek(current===197?0:Math.max(current,0));
}
function crop(c) {
    const box=D.boxes[current][c];
    if(!ped || !box) return [0,0,960,640];
    const [x,y,w,h]=box;
    const height=clamp(Math.max(104,h*1.28,w),104,640);
    const width=height*1.5;
    return [clamp(x+w/2-width/2,0,960-width),clamp(y+h/2-height/2,0,640-height),width,height];
}
function draw(canvas,k,c,area){
    const [x,y,w,h]=area;
    const ctx=canvas.getContext('2d',{alpha:false});
    ctx.imageSmoothingQuality='high';
    ctx.drawImage(sheet,order.indexOf(c)*960+x,k*640+y,w,h,0,0,canvas.width,canvas.height);
}
function updateTiles(){
    const list=camera!==-1?[0,1,2,3]:(all?[3,2,1,0]:[+$('above').value,+$('below').value]);
    const cs=camera===-1?order:[camera], key=list+'|'+cs;
    const g=$('grid');
    if(tileKey!==key){
        g.classList.toggle('single',camera!==-1);
        g.dataset.rows=list.length;
        g.innerHTML=list.flatMap(k=>cs.map(c=>'<button type="button" class="tile" data-stage="'+k+'" data-view="'+c+'" aria-label="放大'+names[k]+' '+cams[c]+'"><div class="label"><b class="color'+k+'">'+names[k]+' · '+cams[c]+'</b><span></span></div><canvas width="960" height="640"></canvas></button>')).join('');
        tileKey=key;
    }
    for(const el of g.children){
        const c=+el.dataset.view, k=+el.dataset.stage;
        const metric = k ? at(k,current,c) : null;
        draw(el.querySelector('canvas'),k,c,crop(c));
        const text=!k?'参考':metric.psnr!=null?fmt(metric.psnr,2)+' dB · '+fmt(metric.ssim,3):'MAE '+fmt(metric.mae);
        el.querySelector('span').textContent=(ped&&!D.boxes[current][c]?'全图 · ':'')+text;
    }
    g.dataset.frame=current;
}
function lineChart() {
    if(curveCam!==camera) {
        curveCam=camera;
        const cs=camera===-1?order:[camera];
        const curves=rows.map(k=>D.boxes.map((_,n)=>avg(cs.map(c=>at(k,n,c).mae))));
        const ymax=Math.ceil(Math.max(...curves.flat())*100)/100;
        const colors=['#93c0ff','#d4abff','#5ce2c5'];
        $('chart').innerHTML='<rect x="462" y="0" width="258" height="108" fill="#89a5cc" opacity=".08"/><path d="M0 54H1182 M594 0V108" stroke="#465770" stroke-dasharray="3,5"/>'+
            curves.map((arr,i)=>'<polyline fill="none" stroke="'+colors[i]+'" stroke-width="1.6" vector-effect="non-scaling-stroke" points="'+arr.map((v,n)=>n*6+','+fmt(103-98*v/ymax,2)).join(' ')+'"/>').join('')+
            '<line id="cursor" stroke="#fff" stroke-width="1.5" y1="0" y2="108" vector-effect="non-scaling-stroke"/>';
        $('chartLabel').textContent=(camera===-1?'三目均值':cams[camera])+' · RGB MAE　0–'+fmt(ymax,2)+'　·　点击曲线跳帧';
    }
    for(const x of ['x1','x2']) $('cursor').setAttribute(x,current*6);
}
function details(){
    const cs=camera===-1?order:[camera];
    const n=current;
    const metrics=rows.map(k=>{
        const seq=cs.map(c=>at(k,n,c));
        const mae=seq.map(x=>fmt(x.mae));
        const pedError=seq.flatMap((x,i)=>x.hits?[cams[cs[i]]+' '+fmt(x.person)]:[]);
        const dt=n?fmt(avg(seq.map(x=>x.dt))):'—';
        return [tag(k),...mae,pedError.join(' / ')||'—',dt];
    });
    $('per').innerHTML=table(['版本',...cs.map(c=>cams[c]+' MAE'),'行人 MAE','帧间 MAE'],metrics);
    $('now').textContent=raw(n)+'　'+(n%5===4?'留出帧':'训练帧')+(n===99?'　·　双窗接缝':n>=114&&n<=130?'　·　行人交接':'');
    lineChart();
}
function update() {
    if(!sheet) return;
    $('number').value=pad(current);
    $('time').textContent=fmt(current/10,1)+' s';
    $('seek').value=current;
    $('prev').disabled=$('back').disabled=current===0;
    $('next').disabled=$('forward').disabled=current===197;
    $('ped').setAttribute('aria-pressed',ped);
    $('all').setAttribute('aria-pressed',all);
    $('above').disabled=$('below').disabled=all;
    $('selects').hidden=camera!==-1;
    $('focus').hidden=camera===-1;
    $('info').textContent=raw(current)+' / 197　·　'+(current%5===4?'留出帧':'训练帧')+'　·　第'+(current<99?'一':'二')+'窗';
    $('caption').textContent=ped?'行人区域按同一机位同步裁切，缺少命中点的机位保留全图。':
        '单路 960 × 640　·　'+(current%5===4?'留出帧显示 PSNR 和 SSIM':'训练帧显示全图 MAE');
    for(const b of $('marks').querySelectorAll('button')) b.classList.toggle('on',+b.dataset.go===current);
    for(const b of $('views').children) b.classList.toggle('on',+b.dataset.cam===camera);
    updateTiles();
    details();
    if($('zoom').open) showZoom();
    const hash='#'+raw(current)+(camera!==-1?'-'+camera:'')+(ped?'-ped':'');
    if(location.hash!==hash && (!playing||current===197) && !(location.hash==='#scores' && window.scrollY>0)) history.replaceState(null,'',hash);
}
function showZoom(){
    if(!sheet) return;
    const k=+$('largeStage').value, w=960/scale,h=640/scale;
    px=clamp(px,w/2,960-w/2);
    py=clamp(py,h/2,640-h/2);
    $('modalHead').textContent=raw(current)+'　'+cams[largeCam]+'　·　'+fmt(scale,1)+'×';
    draw($('detail'),k,largeCam,[px-w/2,py-h/2,w,h]);
}
function openZoom(k,c){
    pause();
    largeCam=c;
    $('largeStage').value=k;
    const [x,y,w,h]=crop(c);
    scale=960/w; px=x+w/2; py=y+h/2;
    $('zoom').showModal();
    showZoom();
}
let drag;
const detail=$('detail');
detail.onpointerdown=e=>{
    detail.setPointerCapture(e.pointerId);
    drag=[e.clientX,e.clientY,px,py];
};
detail.onpointermove=e=>{
    if(!drag) return;
    px=drag[2]-(e.clientX-drag[0])*960/detail.clientWidth/scale;
    py=drag[3]-(e.clientY-drag[1])*640/detail.clientHeight/scale;
    showZoom();
};
detail.onpointerup=e=>{
    if(drag && Math.hypot(e.clientX-drag[0], e.clientY-drag[1])<4){
        px+=(e.offsetX/detail.clientWidth-.5)*960/scale;
        py+=(e.offsetY/detail.clientHeight-.5)*640/scale;
        scale=Math.min(scale*2,8);
        showZoom();
    }
    drag=null;
};
detail.onpointercancel=()=>{drag=null};
$('largeStage').onchange=showZoom;
$('zin').onclick=()=>{scale=Math.min(8,scale*2);showZoom()};
$('zout').onclick=()=>{scale=1;showZoom()};
$('close').onclick=()=>$('zoom').close();
$('zoom').onclick=e=>{if(e.target===$('zoom')) $('zoom').close()};
$('grid').onclick=e=>{
    const tile=e.target.closest('.tile');
    if(tile && sheet) openZoom(+tile.dataset.stage,+tile.dataset.view);
};
$('views').onclick=e=>{
    if(e.target.dataset.cam==null) return;
    camera=+e.target.dataset.cam;
    update();
};
$('ped').onclick=()=>{ped=!ped;update()};
$('all').onclick=()=>{all=!all;update()};
for (const id of ['above','below']){
    $(id).dataset.previous=$(id).value;
    $(id).onchange=()=>{
        const other=$(id==='above'?'below':'above');
        if(other.value===$(id).value) other.value=$(id).dataset.previous;
        other.dataset.previous=other.value;
        $(id).dataset.previous=$(id).value;
        update();
    };
}
document.addEventListener('click',e=>{
    const link=e.target.closest('[data-go]');
    if(!link) return;
    if(link.dataset.focus!=null){
        camera=+link.dataset.focus;
        ped=!!Number(link.dataset.person);
        window.scrollTo({top:0,behavior:'instant'});
    }
    jump(+link.dataset.go);
});
$('chart').onclick=e=>{
    const rect=$('chart').getBoundingClientRect();
    jump(197*(e.clientX-rect.left)/rect.width);
    window.scrollTo({top:0,behavior:'instant'});
};
$('play').onclick=play;
$('prev').onclick=$('back').onclick=()=>jump(target-1);
$('next').onclick=$('forward').onclick=()=>jump(target+1);
$('seek').oninput=e=>jump(+e.target.value);
$('number').onchange=e=>jump(+e.target.value);
$('number').onkeydown=e=>{if(e.key==='Enter')e.target.blur()};
$('choose').onchange=e=>{
    files=new Map([...e.target.files].map(f=>[f.name,f]));
    cache.clear();
    jump(target);
};
document.addEventListener('keydown',e=>{
    if(e.altKey||e.ctrlKey||e.metaKey||e.target.matches('select,input[type=number],input[type=file]'))return;
    if(e.key==='ArrowLeft'||e.key==='ArrowRight'){
        e.preventDefault();
        jump(target+(e.key==='ArrowLeft'?-1:1)*(e.shiftKey?10:1));
    }else if(e.code==='Space'&&!$('zoom').open){
        e.preventDefault();
        play();
    }
});
function readLocation(){
    const m=location.hash.match(/^#raw(\d{1,3})(?:-([012]))?(-ped)?$/);
    if(m){camera=m[2]==null?-1:+m[2];ped=!!m[3];jump(+m[1])}
    else if(current<0) jump(94);
}
window.addEventListener('hashchange',readLocation);
readLocation();
})();
