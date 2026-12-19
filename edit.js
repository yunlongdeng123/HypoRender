'use strict';
(() => {
  const $ = id => document.getElementById(id);
  const screen = $('screen'), slider = $('time'), strip = $('strip');
  const [camera,...panels] = [...screen.querySelectorAll('canvas')].map(c => c.getContext('2d', {alpha:false}));
  const clips = window.STUDY.video_study.clips;
  const number = n => String(n).padStart(3,'0');
  const first = c => c.frame_range_inclusive[0];
  const last = c => c.frame_range_inclusive[1];
  const tabs = [...document.querySelectorAll('[data-clip]')];
  const modes = [...document.querySelectorAll('[data-mode]')];
  const cache = new Map(), pending = new Map();
  const base = 'assets/frames/';
  const frameName = n => number(n)+'.webp';
  const cameraName = n => 'actual/'+frameName(n);
  const sheetName = c => c.id+'.webp';
  const previews = new Map();
  let clip, raw, generation=0, timer, warmed=false;

  // Pair and camera share a raw index. Never show the previous camera frame during a seek.
  function get(name, priority='auto'){
    if(cache.has(name))return Promise.resolve(cache.get(name));
    if(pending.has(name))return pending.get(name);
    const pic = new Image();
    pic.fetchPriority = priority;
    pic.src = base+name;
    const ready = pic.decode().then(()=>{
      const sheet = clips.find(c=>sheetName(c)===name);
      const width = sheet ? 4*624 : name.startsWith('actual/') ? 832 : 1664;
      const height = sheet ? Math.ceil(sheet.frame_count/4)*180 : 480;
      if(pic.naturalWidth!==width || pic.naturalHeight!==height)throw Error('Invalid dimensions: '+name);
      if(width===832&&!previews.has(name)){
        const thumb=document.createElement('canvas');
        thumb.width=312;thumb.height=180;
        thumb.getContext('2d',{alpha:false}).drawImage(pic,0,0,312,180);
        previews.set(name,thumb);
      }
      cache.set(name,pic);
      // Bound HD image memory. Small camera previews stay available for scrubbing.
      if(cache.size>14){
        for(const key of cache.keys()){
          if(key===cameraName(raw)||key===frameName(raw)||clips.some(c=>key===sheetName(c)||key===frameName(first(c))))continue;
          cache.delete(key);
          break;
        }
      }
      return pic;
    }).finally(()=>pending.delete(name));
    pending.set(name,ready);
    return ready;
  }

  function paint(){
    const name=cameraName(raw), photo=cache.get(name)||previews.get(name);
    const full=cache.has(frameName(raw));
    const img=cache.get(frameName(raw))||cache.get(sheetName(clip));
    const i = raw-first(clip);
    const w = full?832:312, h = full?480:180;
    const x = full?0:(i%4)*624, y = full?0:Math.floor(i/4)*180;
    if(photo)camera.drawImage(photo,0,0,832,480);
    camera.canvas.parentElement.classList.toggle('ready',!!photo);
    panels.forEach((ctx,j)=>{
      if(img)ctx.drawImage(img,x+j*w,y,w,h,0,0,832,480);
      ctx.canvas.parentElement.classList.toggle('ready',!!img);
    });
    if(img&&photo){
      screen.dataset.raw=String(raw);
      screen.dataset.resolution=full&&cache.has(name)?'full':'preview';
    }else{
      delete screen.dataset.raw;
      delete screen.dataset.resolution;
    }
    screen.setAttribute('aria-busy',String(!img||!photo));
  }

  function thumbnails(){
    const canvas = $('thumbs'), sheet = cache.get(sheetName(clip));
    const width = strip.clientWidth, height = strip.clientHeight;
    if(!width||!height||!sheet)return;
    const scale = Math.min(devicePixelRatio||1,2);
    canvas.width = Math.round(width*scale);
    canvas.height = Math.round(height*scale);
    const n = Math.min(clip.frame_count, Math.max(3,Math.round(width/height*.57)));
    const c = canvas.getContext('2d');
    for(let j=0;j<n;j++){
      const i = Math.round((clip.frame_count-1)*j/(n-1));
      const x = Math.round(canvas.width*j/n), end = Math.round(canvas.width*(j+1)/n);
      c.drawImage(sheet,i%4*624,Math.floor(i/4)*180,312,180,x,0,end-x-1,canvas.height);
    }
  }

  function warmOther(){
    if(warmed||navigator.connection?.saveData)return;
    warmed=true;
    const other = clips.find(c=>c!==clip);
    get(frameName(first(other)),'low').catch(()=>{});
    get(sheetName(other),'low').catch(()=>{});
  }

  // Generate the small scrub previews in the browser, with two low-priority requests at most.
  let warmGeneration=0;
  function warmCamera(cut){
    if(navigator.connection?.saveData)return;
    const token=++warmGeneration;
    let warmIndex=first(cut);
    async function next(){
      while(token===warmGeneration&&warmIndex<=last(cut)){
        const name=cameraName(warmIndex++);
        if(!previews.has(name))await get(name,'low').catch(()=>{});
      }
    }
    next();next();
  }

  function request(n,immediate=false){
    clearTimeout(timer);
    const current=++generation;
    raw=Math.min(last(clip),Math.max(first(clip),n));
    const file=frameName(raw), sheet=sheetName(clip), photo=cameraName(raw);
    $('frameError').hidden=true;
    slider.value=raw;
    $('backFrame').disabled=raw===first(clip);
    $('forwardFrame').disabled=raw===last(clip);
    const label='第 '+number(raw)+' 帧';
    $('frame').textContent=label;
    slider.setAttribute('aria-valuetext',label);
    strip.style.setProperty('--at',100*(raw-first(clip))/(last(clip)-first(clip))+'%');
    paint();
    if(!cache.has(sheet)){
      get(sheet).then(()=>{
        if(current!==generation)return;
        thumbnails();
        paint();
      }).catch(()=>{ /* The individual pair works even if the sheet is offline. */ });
    }
    if(cache.has(file)&&cache.has(photo))return;
    const load=()=>Promise.allSettled([get(file,'high'),get(photo,'high')]).then(results=>{
      if(current!==generation)return;
      paint();
      if(results.some(r=>r.status==='rejected')){
        screen.setAttribute('aria-busy','false');
        $('frameError').querySelector('span').textContent='部分画面未能加载。';
        $('frameError').hidden=false;
      }else warmOther();
    });
    if(immediate)load();
    else timer=setTimeout(load,85);
  }

  function select(next,n=first(next)){
    clip=next;
    tabs.forEach(btn=>btn.setAttribute('aria-pressed',String(clips[+btn.dataset.clip]===clip)));
    slider.min=first(clip);
    slider.max=last(clip);
    screen.dataset.clipId=clip.id;
    $('thumbs').width=1;
    thumbnails();
    request(n,true);
    warmCamera(clip);
  }

  const param = Number(new URLSearchParams(location.search).get('edit'));
  const initial = clips.find(c=>Number.isInteger(param)&&param>=first(c)&&param<=last(c));
  function init(){if(!clip)select(initial||clips[0],initial?param:first(clips[0]))}
  if(initial||['#editing','#comparison','#recam'].includes(location.hash)||!window.IntersectionObserver)init();
  else{
    const io=new IntersectionObserver(([e])=>{
      if(e.isIntersecting){io.disconnect();init()}
    },{rootMargin:'340px'});
    io.observe(screen);
  }
  if(window.ResizeObserver)new ResizeObserver(()=>{if(clip)thumbnails()}).observe(strip);
  else window.addEventListener('resize',()=>{if(clip)thumbnails()});
  for(const btn of tabs)btn.onclick=()=>{
    const next=clips[+btn.dataset.clip];
    if(next!==clip)select(next);
  };
  for(const btn of modes)btn.onclick=()=>{
    modes.forEach(b=>b.setAttribute('aria-pressed',String(b===btn)));
    screen.dataset.view=btn.dataset.mode;
    $('split').hidden=btn.dataset.mode!=='wipe';
  };
  $('split').oninput=()=>screen.style.setProperty('--split',$('split').value+'%');
  $('retryFrame').onclick=()=>request(raw,true);
  $('backFrame').onclick=()=>{init();request(raw-1,true)};
  $('forwardFrame').onclick=()=>{init();request(raw+1,true)};
  slider.oninput=()=>{const next=+slider.value;init();request(next)};
  slider.onchange=()=>{if(clip)request(+slider.value,true)};

  // In side-by-side mode a horizontal drag also scrubs time. Wipe mode owns its own divider.
  let drag=null;
  screen.onpointerdown=e=>{
    if(screen.dataset.view!=='pair'||!e.isPrimary||e.button!==0||e.target.closest('button'))return;
    init();
    drag={pointer:e.pointerId,x:e.clientX,start:raw};
    screen.setPointerCapture(e.pointerId);
  };
  screen.onpointermove=e=>{
    if(!drag||drag.pointer!==e.pointerId)return;
    const width=Math.min(540,screen.clientWidth*.86);
    const delta=Math.round((e.clientX-drag.x)/width*(clip.frame_count-1));
    const n=Math.max(first(clip),Math.min(last(clip),drag.start+delta));
    if(n!==raw)request(n);
  };
  screen.onlostpointercapture=()=>{if(drag){drag=null;request(raw,true)}};
})();
