(() => {
  'use strict';
  const $=id=>document.getElementById(id);
  const data=window.sceneSingle || {};
  const proof=window.sceneProof || {};
  const cases={
    a9_speed:['a9 变速','仅调整白色 Mazda a9 的速度轨迹。','a9 速度轨迹'],
    a7_delete:['删除 a7','仅移除前右白色皮卡 a7 及其动态阴影。','移除白色皮卡 a7'],
    ego_right_1:['自车向右 1 米','仅将自车三目机位整体向右平移 1 米。','机位右移 1 米']
  };
  const views={front_left:'左前视',front:'正前视',front_right:'右前视',triple:'三目同步'};
  const angles=Object.keys(views).slice(0,3);
  const titles={base:'原生 · 未编辑',native:'原生 · 已编辑',candidate:'Qwen 锚点补全',
    qwen:'逐帧 Qwen',recam:'ReCam · 整图编辑',base_recam:'ReCam · 未编辑',protected:'局部合成',pickup_soft:'车顶残影修复',a7_edge:'显露边缘修复',right_local:'右前局部补全',aligned:'跨窗平滑'};
  const layouts={all:'逐层对照',pair:'双图对照',one:'单图'};
  const pad=n=>'raw'+String(n).padStart(3,'0');
  const span=(a,b)=>pad(a)+'–'+pad(b);
  const fmt=(n,d=2)=>Number.isFinite(n)?n.toFixed(d).replace(/^-0(?=\.0+$|$)/,'0'):'—';
  const present=n=>n!==null && n!==undefined && n!=='' && Number.isFinite(Number(n));
  const number=n=>present(n)?Number(n):null;
  const signed=n=>present(n)?(+fmt(n)>0?'+':'')+fmt(n):'—';
  const timeString=t=>Number(t.toFixed(3)).toFixed(1)+' 秒';
  const params=new URLSearchParams(location.search);
  const records=data.cases||{};
  const screen=$('screen');
  let chosen=Object.hasOwn(cases,params.get('case'))?params.get('case'):
    Object.keys(cases).find(k=>Object.keys(records[k]?.videos||{}).length)||'a9_speed';
  let camera=Object.hasOwn(views,params.get('camera'))?params.get('camera'):'front';
  let layout=Object.hasOwn(layouts,params.get('layout'))?params.get('layout'):'all';
  let item, start, end, fps, raw, rows, choices, visible, highlight, vids, session, timer;
  let playing=false, preferred=(params.get('method')||'').split(',').filter(k=>Object.hasOwn(titles,k));
  if(preferred.includes('right_local') && params.get('layout')!=='all' && layout!=='one') {
    layout='pair';
    if(preferred.length===1)preferred=['base_recam','right_local'];
  }
  if(preferred.includes('aligned') && params.get('layout')!=='all' && layout!=='one') {
    layout='pair';
    if(preferred.length===1)preferred=['recam','aligned'];
  }
  if(preferred.includes('a7_edge') && params.get('layout')!=='all' && layout!=='one') {
    layout='pair';
    if(preferred.length===1)preferred=['base_recam','a7_edge'];
  }
  if(preferred.includes('pickup_soft') && params.get('layout')!=='all' && layout!=='one') {
    layout='pair';
    if(preferred.length===1)preferred=['base_recam','pickup_soft'];
  }
  const requestedLocal=preferred.includes('protected') && params.get('layout')!=='all';
  if(requestedLocal && layout!=='one') {
    layout='pair';
    if(preferred.length===1)preferred=['base_recam','protected'];
  }
  const dom=(tag,text,cls)=>{
    const n=document.createElement(tag);
    if(text!==undefined)n.textContent=text;
    if(cls)n.className=cls;
    return n;
  };
  function button(label,fn,on) {
    const b=dom('button',label);
    b.type='button'; b.onclick=fn;
    if(on!==undefined)b.setAttribute('aria-pressed',String(on));
    return b;
  }
  function options(id,items,value,fn) {
    $(id).replaceChildren(...Object.entries(items).map(([k,label])=>{
      const b=button(label,()=>fn(k),k===value);
      b.dataset.value=k;
      return b;
    }));
  }
  function parseVideo(stage,cam) {
    if(stage==='pickup_soft' && (cam!=='front' || chosen!=='a9_speed'))return null;
    if(stage==='candidate' && (chosen!=='a7_delete' || !['front','front_right'].includes(cam)))return null;
    if(stage==='protected' && (cam!=='front' || !['a9_speed','a7_delete'].includes(chosen)))return null;
    const value=item.videos?.[stage]?.[cam];
    const v=typeof value==='string'?{path:value}:value;
    if (!v?.path) return null;
    const lo=Number(v.raw_start??start), count=Number(v.frames??(end-lo+1));
    const hi=Number(v.raw_end??(lo+count-1)), rate=Number(v.fps??fps);
    if (![lo,hi].every(Number.isInteger) || hi<lo || rate<=0) return null;
    return {url:'single/media/'+v.path,lo,hi,rate,aspect:v.width && v.height?v.width/v.height:null};
  }
  function stream(stage,cam) {
    const direct=parseVideo(stage,cam);
    const clips=direct?[direct]:cam==='triple'?angles.map(a=>parseVideo(stage,a)):[];
    if(!clips.length || clips.some(c=>!c)) return null;
    const lo=Math.max(start,...clips.map(v=>v.lo)), hi=Math.min(end,...clips.map(v=>v.hi));
    return hi>=lo?{stage,clips,lo,hi}:null;
  }
  const hasFrame=source=>raw>=source.lo && raw<=source.hi;
  function count(value) {
    if (typeof value!=='object' || value===null) return number(value);
    const values=Array.isArray(value)?value:angles.map(k=>value[k]);
    if(camera!=='triple')return number(values[angles.indexOf(camera)]);
    return values.length===3 && values.every(present)?values.reduce((a,v)=>a+Number(v),0):null;
  }
  function metric(row) {
    if (chosen==='a9_speed') return [number(row?.v0_mps),number(row?.v_mps)];
    if (chosen==='a7_delete') return [count(row?.a7_pixels),count(row?.a7_after)];
    const d=number(row?.offset_right_m);
    return [d===null?null:0,d];
  }
  function interest() {
    if (present(item.preferred_raw)) return Number(item.preferred_raw);
    let best=Math.round((start+end)/2), score=0;
    if (chosen!=='ego_right_1') for(const [i,row] of rows) {
      const [before,after]=metric(row);
      const delta=chosen==='a7_delete' ? (before||0) :
        before!==null&&after!==null ? Math.abs(after-before) : Math.abs(number(row.delta_m)||0);
      if(delta>score) {score=delta; best=i;}
    }
    return best;
  }
  function setCase(next,initial=false) {
    chosen=next; item=records[chosen]||{};
    profiles?.show(chosen==='a9_speed');
    fps=Number(item.fps??data.fps??10);
    start=Number(item.raw_start??data.raw_start??0);
    end=Number(item.raw_end??(start+Number(item.frames??data.frames??199)-1));
    rows=new Map();
    for (const [i,row] of Object.entries(item.rows||[])) {
      if (!row) continue;
      const k=Number(row.raw??(Array.isArray(item.rows)?start+Number(i):i.replace(/^raw/,'')));
      if(Number.isInteger(k) && k>=start && k<=end) rows.set(k,{...row,
        t:row.t??row.time_s,v0_mps:row.v0_mps??row.a9_speed_mps,v_mps:row.v_mps??row.a9_edited_speed_mps,
        delta_m:row.delta_m??row.a9_longitudinal_delta_m});
    }
    const available=c=>Object.keys(titles).some(m=>stream(m,c));
    if(!available(camera)) camera=Object.keys(views).find(available)||'front';
    const requested=number(params.get('raw')?.replace(/^raw/,''));
    if(initial)raw=requested??interest();
    raw=clamp(raw);
    $('time').min=start; $('time').max=end;
    let description=cases[chosen][1];
    if(chosen==='a9_speed' && rows.size) {
      const peak=rows.get(interest()), last=rows.get(end);
      if(present(peak?.v_mps) && present(peak.v0_mps) && present(last?.delta_m) && peak.v_mps<peak.v0_mps) {
        description='a9 最大降速 '+fmt(peak.v0_mps-peak.v_mps)+' m/s，末帧纵向位置变化 '+signed(+last.delta_m)+' m。';
      }
    }
    $('description').textContent=description+'其余交通沿原始时间线继续运动。';
    $('change').textContent=cases[chosen][2];
    $('range').textContent=span(start,end)+'　·　'+(end-start+1)+' 帧　·　'+fps+' Hz';
    $('actors').href='../checks/registry_check.json#'+
      (chosen==='a7_delete'?'a7':'a9');
    options('cases',Object.fromEntries(Object.entries(cases).map(([k,r])=>[k,r[0]])),chosen,k=>setCase(k));
    render();
  }
  function clamp(n) { return Math.min(end,Math.max(start,Math.round(n))); }
  function select(stage) {
    const other={base:'native',native:'base',candidate:'native',qwen:'native',base_recam:'recam',protected:'base_recam',pickup_soft:'protected',a7_edge:'protected',right_local:'base_recam',aligned:'recam',
      recam:choices.includes('base_recam')?'base_recam':choices.includes('qwen')?'qwen':'native'}[stage];
    const first=choices.includes(other)?other:choices.find(k=>k!==stage);
    layout=first?'pair':'one';
    preferred=stage==='base'?[stage,first]:[first,stage];
    if(!hasFrame(vids[stage])) raw=vids[stage].lo;
    render();
  }
  function configure() {
    vids=Object.fromEntries(Object.keys(titles).map(k=>[k,stream(k,camera)]));
    choices=Object.keys(titles).filter(k=>vids[k]);
    $('unavailable').hidden=true;
    if(preferred.some(id=>['a7_edge','pickup_soft','aligned','right_local'].includes(id) && !vids[id])) {
      layout='all'; preferred=[];
    }
    if(preferred.includes('protected') && !vids.protected){
      $('unavailable').hidden=!requestedLocal || screen.hasAttribute('data-raw');
      layout='all'; preferred=[];
    }
    const complete=k=>vids[k]?.lo===start && vids[k].hi===end;
    const compare=chosen!=='a7_delete' && complete('base_recam') && complete('recam');
    let defaults=vids.right_local?['base','native','candidate','right_local']:['base','native',compare?'base_recam':vids.candidate?'candidate':'qwen','recam'].filter(k=>vids[k]);
    if (!defaults.length || (defaults.length===1 && vids.base_recam)) defaults=choices.filter(k=>k!=='protected');
    const order=[...new Set([...preferred,...defaults,...choices])].filter(k=>vids[k]);
    visible=layout==='all'?defaults:order.slice(0,layout==='pair'?2:1);
    $('angle').textContent=views[camera];
    options('camera',views,camera,c=>{camera=c;render();});
    for(const b of $('camera').children) b.disabled=!Object.keys(titles).some(k=>stream(k,b.dataset.value));
    options('layout',layouts,layout,l=>{
      if(l==='all') preferred=[];
      else if(layout==='all') preferred=l==='one'?[...visible].reverse():['base','native'];
      layout=l; render();
    });
    for(const b of $('layout').children) b.disabled=!choices.length || (b.dataset.value==='pair'&&choices.length<2);
    $('sources').replaceChildren();
    for (const [id,title] of Object.entries(titles)) {
      const v=vids[id];
      if(!v)continue;
      const n=button('',()=>select(id));
      n.append(dom('span',title),dom('span',span(v.lo,v.hi)));
      n.dataset.source=id;
      n.classList.toggle('shown',visible.includes(id));
      n.title='对照查看 '+title;
      $('sources').append(n);
    }
    const partial=choices.some(k=>vids[k].lo>start || vids[k].hi<end);
    $('coverage-note').textContent=!choices.length?'核验后按相机和方法分别发布。':partial?
      '黄色表示当前帧超出视频范围。':vids.candidate?(camera==='front_right'?'右前视 5 个固定参考锚点，未做 ReCam。':'11 个固定参考锚点沿路面双向重投影。'):
      camera!=='front' && stream('recam','front') && !vids.recam?'编辑后 ReCam 仅发布正前视。':
      vids.recam?'ReCam 输入为本次 35K 原生编辑结果。':'选择任一方案可切换至双图对照。';
    const restored=vids.right_local?'right_local':{a9_speed:'pickup_soft',a7_delete:'a7_edge',ego_right_1:'aligned'}[chosen];
    const compareResult=$('repaired');
    compareResult.hidden=!(vids[restored] && vids.base_recam);
    compareResult.textContent='对照未编辑 ReCam 与'+titles[restored];
    compareResult.onclick=()=>{
      preferred=['base_recam',restored];
      layout='pair';
      render();
    };
    $('local-info').hidden=!vids.protected;
    $('local-link').hidden=!vids.base_recam;
    drawFlow();
    $('empty').hidden=!!choices.length;
    screen.hidden=!choices.length;
    for (const id of ['time','play','prev','next','rate']) $(id).disabled=!choices.length && !rows.size;
    $('zoom').hidden=!choices.length || camera==='triple';
    screen.classList.remove('zoom');
    $('zoom').setAttribute('aria-pressed','false'); $('zoom').textContent='同步放大';
    const missingSides=camera==='triple' && stream('recam','front') && !vids.recam?
      ['front_left','front_right'].filter(c=>!stream('recam',c)).map(c=>views[c]):[];
    $('view-note').textContent=!choices.length?'':missingSides.length?
      missingSides.join('、')+'暂无编辑版 ReCam。三目只对照三路均已发布的视频。':
      camera==='triple'?'从左到右依次为左前、正前、右前视。':
      visible.includes('aligned')?'跨窗平滑只处理交接处 8 帧，先对齐同一时刻的两张预测，再逐步切换。':
      visible.includes('right_local')?'右前局部补全在未编辑 ReCam 上合成同摄 Qwen 路面，编辑后未再过 ReCam。':
      visible.includes('a7_edge')?'在局部合成后消除右侧轿车边缘白线，并修复 a13 的车尾下缘。':
      visible.includes('pickup_soft')?'在局部合成后，用同帧 a9 删除版修复新露出的 a20 下缘和车顶残影。':
      visible.includes('protected')?'局部合成在整图推理之后进行，区外沿用未编辑 ReCam。':
      layout==='all'?'同一原始时刻 · 可切换双图，自选任意两种结果。':'切换方案时保留原始帧号。';
  }
  function drawFlow() {
    const recam=stream('recam','front'), anchor=stream('candidate','front');
    $('output').hidden=$('recam-arrow').hidden=!recam;
    $('output').parentElement.classList.toggle('short',!recam);
    $('input').replaceChildren(anchor?titles.candidate:'原生编辑',dom('small',anchor?'正前视 · 原车位':'三目同步'));
    $('output').replaceChildren('ReCam',dom('small',recam?'正前视 · '+(recam.hi-recam.lo+1)+' 帧':''));
    $('method').textContent=anchor?
      (stream('candidate','front_right')?'a7 删除使用 11 个正前和 5 个右前静态锚点，分别补全同一机位的路面。正前视继续处理 ReCam。':'a7 删除的正前视使用 Qwen 锚点补全。左前视和右前视保留原生编辑结果。'):
      recam?(chosen==='ego_right_1'?'ReCam 使用同帧实拍作源图，右移后的 35K 原生渲染作条件。':'正前视使用本次 35K 原生编辑结果作为 ReCam 源图和条件。'):
      '三目随原始时刻同步渲染，保留编辑前后两组画面。';
  }
  function plot() {
    const graph=$('graph');
    graph.replaceChildren();
    const series=Array.from({length:end-start+1},(_,i)=>metric(rows.get(start+i)));
    const values=series.flat().filter(Number.isFinite);
    graph.hidden=!values.length;
    if(graph.hidden) return;
    graph.setAttribute('aria-valuemin',start); graph.setAttribute('aria-valuemax',end);
    const ns='http://www.w3.org/2000/svg';
    const svg=document.createElementNS(ns,'svg');
    svg.setAttribute('viewBox','0 0 240 95'); svg.setAttribute('preserveAspectRatio','none');
    const add=(tag,attrs)=>{
      const obj=document.createElementNS(ns,tag);
      for(const [k,v] of Object.entries(attrs))obj.setAttribute(k,String(v));
      svg.append(obj);
    };
    const lo=Math.min(0,...values), hi=Math.max(1,...values);
    for(const y of [9,48,86]) add('line',{x1:0,x2:240,y1:y,y2:y,class:'hline'});
    for(const i of [0,1]) {
      let d='', connect=false;
      for(const [index,pair] of series.entries()) {
        const v=pair[i];
        if(v===null) {connect=false;continue;}
        const x=240*index/Math.max(1,end-start),y=86-77*(v-lo)/(hi-lo);
        d+=(connect?'L':'M')+x+','+y;
        connect=true;
      }
      if(d) add('path',{d,stroke:i?'#80e2cd':'#98c3f7','stroke-dasharray':i?'none':'4 3'});
    }
    add('line',{y1:0,y2:95,class:'vline'});
    const ticks=dom('div',undefined,'ticks');
    for(const i of [start,Math.round((start+end)/2),end]) ticks.append(dom('span',pad(i)));
    graph.append(svg,ticks);
    const target=e=>{
      const r=svg.getBoundingClientRect();
      seek(start+(end-start)*(e.clientX-r.left)/r.width);
    };
    graph.onpointerdown=e=>{graph.setPointerCapture(e.pointerId); target(e);};
    graph.onpointermove=e=>{if(graph.hasPointerCapture(e.pointerId))target(e);};
  }
  function drawReadout() {
    const row=rows.get(raw);
    const t=number(row?.t)??raw/fps;
    $('clock').textContent=pad(raw)+' · '+timeString(t);
    $('raw').textContent=pad(raw);
    $('time').value=raw;
    $('time').setAttribute('aria-valuetext',$('clock').textContent);
    $('delete-link').href='../../S1_front3_recam199_20261211/interim_20261212/index.html?mode=edit&raw='+raw;
    if(vids.protected && vids.base_recam) {
      $('local-link').hidden=!hasFrame(vids.protected) || !hasFrame(vids.base_recam);
      $('local-link').href='?case='+chosen+'&camera=front&method=protected&raw='+raw;
      $('local-link').textContent=pad(raw)+' 对照 ↗';
    }
    const graph=$('graph');
    graph.setAttribute('aria-valuenow',raw);
    const vline=graph.querySelector('.vline');
    if(vline) for(const k of ['x1','x2'])vline.setAttribute(k,240*(raw-start)/Math.max(1,end-start));
    const box=$('numbers');
    box.replaceChildren();
    const [before,after]=metric(row);
    const measure=dom('div',undefined,'measures');
    for(const [label,n] of [['原始',before],['编辑后',after]]) {
      const block=dom('div');
      block.append(dom('span',label),dom('strong',fmt(n,chosen==='a7_delete'?0:2)));
      measure.append(block);
    }
    box.append(measure);
    function note(label,value) {
      const part=dom('div',undefined,'secondary');
      part.append(dom('span',label),dom('b',value));
      box.append(part);
    }
    if(chosen==='a9_speed') {
      $('metric-title').textContent='a9 速度 · m/s';
      note('速度变化',before!==null&&after!==null?signed(after-before)+' m/s':'—');
      note('位置变化',present(row?.delta_m)?signed(Number(row.delta_m))+' m':'—');
      if(present(row?.rear_gap_m)) note('自车与 a9 净距',fmt(+row.rear_gap_m)+' m');
      if(present(row?.front_gap_m)) note('a9 与 a20 净距',fmt(+row.front_gap_m)+' m');
    } else if(chosen==='a7_delete') {
      $('metric-title').textContent='a7 可见像素'+(typeof row?.a7_pixels==='number'?' · 正前视':'');
      note('目标状态','前右白色皮卡已删除');
    } else {
      $('metric-title').textContent='自车右移 · m';
      note('目标偏移','+1.00 m');
    }
    if(before===null && after===null) note('当前帧','暂无标注');
    for(const b of $('jump').children)b.setAttribute('aria-pressed',String(+b.dataset.raw===raw));
    for(const b of $('sources').querySelectorAll('button'))b.classList.toggle('outside',!hasFrame(vids[b.dataset.source]));
  }
  function wait(video,event,signal) {
    return new Promise((resolve,reject)=>{
      const done=(fn,error)=>{
        signal.removeEventListener('abort',cancel);
        video.removeEventListener(event,ok);
        video.removeEventListener('error',fail);
        fn(error);
      };
      const ok=()=>done(resolve);
      const cancel=()=>done(reject,new Error('cancelled'));
      const fail=()=>done(reject,new Error('媒体读取失败'));
      if(signal.aborted)return cancel();
      signal.addEventListener('abort',cancel);
      video.addEventListener(event,ok);
      video.addEventListener('error',fail);
    });
  }
  async function seekVideo(video,target,signal) {
    if(!video.seeking && Math.abs(video.currentTime-target)<.001)return;
    const pending=wait(video,'seeked',signal);
    video.currentTime=target;
    await pending;
  }
  function tile(stage,index,ctx) {
    const src=vids[stage], multi=src.clips.length>1, triple=camera==='triple';
    const fig=dom('figure'), head=dom('figcaption'), stack=dom('div',undefined,multi?'stack multi':'stack');
    fig.dataset.stage=stage;
    if(layout==='all') head.append(dom('strong',titles[stage]));
    else {
      const picker=dom('select');
      picker.setAttribute('aria-label','选择第 '+(index+1)+' 个方案');
      for(const k of choices) picker.add(new Option(titles[k],k,false,k===stage));
      picker.onchange=()=>{
        preferred=[...visible];
        const idx=preferred.indexOf(picker.value);
        if(idx>=0)preferred[idx]=stage;
        preferred[index]=picker.value; render();
      };
      head.append(picker);
    }
    if(!multi) {
      const link=dom('a','视频 ↗');
      link.href=src.clips[0].url; link.target='_blank'; link.rel='noopener';
      head.append(link);
    }
    fig.append(head);
    if(triple) {
      const rig=dom('div',undefined,'rig');
      for(const c of angles)rig.append(dom('span',views[c]));
      fig.append(rig);
    }
    stack.style.aspectRatio=src.clips[0].aspect*(multi?3:1) || (triple?2496:832)/480;
    const missing=dom('div',undefined,'missing');
    const info=dom('strong','加载中');
    missing.append(info,dom('span',span(src.lo,src.hi)));
    const slot={src,fig,stack,missing,info,parts:[]};
    ctx.slots.push(slot);
    src.clips.forEach((c,j)=>{
      const pane=dom('div'), v=dom('video');
      v.preload='auto'; v.muted=true; v.playsInline=true;
      v.setAttribute('aria-label',titles[stage]+' '+views[multi?angles[j]:camera]);
      pane.append(v); stack.append(pane);
      const ready=wait(v,'loadeddata',ctx.control.signal).then(()=>{
        if(!v.videoHeight || !Number.isFinite(v.duration) || v.duration*c.rate+.1<c.hi-c.lo+1)
          throw new Error('视频长度与清单不一致');
        if(j===0)stack.style.aspectRatio=(v.videoWidth/v.videoHeight)*(multi?3:1);
      }).catch(err=>{slot.error=err.message;});
      slot.parts.push({v,c,ready});
      v.src=c.url;
    });
    stack.append(missing);
    stack.onpointermove=e=>{
      if(!screen.classList.contains('zoom'))return;
      const r=stack.getBoundingClientRect();
      screen.style.setProperty('--x',100*(e.clientX-r.left)/r.width+'%');
      screen.style.setProperty('--y',100*(e.clientY-r.top)/r.height+'%');
    };
    fig.append(stack); return fig;
  }
  function pause() {
    clearTimeout(timer); playing=false;
    $('play').textContent='播放'; $('play').setAttribute('aria-pressed','false');
  }
  function cover(slot) {
    const inside=hasFrame(slot.src);
    if(!inside || slot.error) {
      slot.missing.hidden=false;
      slot.info.textContent=inside?slot.error:pad(raw)+' 未覆盖';
      for (const {v} of slot.parts) v.style.visibility='hidden';
    }
  }
  async function sync(ctx) {
    if(!ctx || ctx.busy || ctx.control.signal.aborted)return;
    ctx.busy=true; screen.setAttribute('aria-busy','true');
    clearTimeout(timer);
    let begin;
    do {
      begin=performance.now();
      const frame=raw;
      await Promise.all(ctx.slots.map(async slot=>{
        cover(slot);
        if(!hasFrame(slot.src) || slot.error)return;
        try {
          await Promise.all(slot.parts.map(async ({v,c,ready})=>{
            await ready;
            if(slot.error || ctx.control.signal.aborted || frame!==raw)return;
            await seekVideo(v,(frame-c.lo+.35)/c.rate,ctx.control.signal);
          }));
          if(frame!==raw || ctx.control.signal.aborted)return;
          if(slot.error) {cover(slot);return;}
          for(const {v} of slot.parts)v.style.visibility='visible';
          slot.missing.hidden=true;
        } catch(err) {
          if(!ctx.control.signal.aborted){slot.error=err.message; cover(slot);}
        }
      }));
      // seeked can precede the first compositor update on a newly opened file.
      if(!document.hidden && ctx.rendered===undefined)
        await new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(done)));
      if(ctx.control.signal.aborted)return;
      ctx.rendered=frame;
    } while(ctx.rendered!==raw);
    ctx.busy=false; screen.dataset.raw=raw;
    screen.setAttribute('aria-busy','false');
    if(playing)timer=setTimeout(()=>seek(raw>=end?start:raw+1,true),
      Math.max(0,1000/fps/Number($('rate').value)+begin-performance.now()));
  }
  function seek(n,auto=false) {
    if(!auto)pause();
    raw=clamp(n); drawReadout();
    session.slots.forEach(cover);
    sync(session);
  }
  function render() {
    pause(); session?.control.abort();
    for(const v of screen.querySelectorAll('video')){v.removeAttribute('src');v.load();}
    session={control:new AbortController(),slots:[]};
    configure(); plot();
    highlight=interest();
    const marks=new Map([[start,'首帧'],[end,'末帧']]);
    if(highlight>start && highlight<end) marks.set(highlight,pad(highlight));
    if(chosen==='a9_speed' && vids.recam?.lo<=119 && vids.recam.hi>=119)marks.set(119,pad(119));
    for(const k of visible) {
      if(vids[k].lo>start) marks.set(vids[k].lo,pad(vids[k].lo));
      if(vids[k].hi<end) marks.set(vids[k].hi,pad(vids[k].hi));
    }
    $('jump').replaceChildren(...[...marks].sort((a,b)=>a[0]-b[0]).map(([n,label])=>{
      const b=button(label,()=>seek(n));
      b.dataset.raw=n; b.title=pad(n); return b;
    }));
    screen.className=camera==='triple'?'triple':visible.length===1?'one':'';
    screen.replaceChildren(...visible.map((k,i)=>tile(k,i,session)));
    drawReadout(); sync(session);
  }
  function locate(name,n) {
    camera='front'; layout='all'; preferred=[]; raw=n;
    setCase(name);
    $('work').scrollIntoView({block:'start'});
  }
  function showAnchors() {
    const labels={base:'原生 · 未编辑',native:'原生 · 删除 a7',static:'独立静态层 · 输入',
      prediction:'独立静态层 · Qwen 修复',full:'全图合成 · W/α',candidate:'局部补全 · 最终输入'};
    const pairs={edit:['原生删车','base','native'],repair:['静态修复','static','prediction'],
      merge:['合成范围','full','candidate'],result:['补全前后','native','candidate']};
    const path=(row,key)=>row[key]?.path || row[key];
    const anchors=(proof.anchors||[]).filter(a=>a && present(a.raw) && Number.isInteger(+a.raw) &&
      Object.keys(labels).every(k=>typeof path(a,k)==='string' && path(a,k))).sort((a,b)=>a.raw-b.raw);
    if(!anchors.length)return;
    $('anchors').hidden=false;
    $('proof-count').textContent=anchors.length+' 个锚点';
    $('proof-method').textContent='Qwen 根据本次 35K 静态层和固定道路参考生成锚点。按路面高度投影到 199 帧，用静态层的可见贡献补路面。a13 新露出的车尾用同车可见一侧估计颜色。';
    let selected=anchors.find(a=>+a.raw===raw)||anchors[0], pair='result';
    function update() {
      const frame=pad(+selected.raw);
      for(const b of $('keys').children)b.setAttribute('aria-pressed',String(+b.dataset.raw===+selected.raw));
      for(const b of $('pairs').children)b.setAttribute('aria-pressed',String(b.dataset.value===pair));
      $('locate').textContent='定位主视频 · '+frame+' ↑';
      $('proof-images').replaceChildren(...pairs[pair].slice(1).map(key=>{
        const fig=dom('figure'), title=dom('figcaption'), link=dom('a'), img=dom('img');
        fig.dataset.image=key;
        title.append(dom('strong',labels[key]),dom('span',frame,'raw'));
        img.src='single/evidence/'+path(selected,key);
        img.width=480; img.height=320; img.alt='a7 '+frame+' '+labels[key];
        link.href=img.src; link.target='_blank'; link.rel='noopener'; link.title='查看原图';
        link.append(img); fig.append(title,link);
        return fig;
      }));
    }
    options('pairs',Object.fromEntries(Object.entries(pairs).map(([key,p])=>[key,p[0]])),pair,
      key=>{pair=key;update();});
    $('keys').replaceChildren(...anchors.map(a=>{
      const b=button(pad(+a.raw),()=>{selected=a;update();});
      b.dataset.raw=a.raw;
      return b;
    }));
    $('locate').onclick=()=>locate('a7_delete',+selected.raw);
    update();
  }
  function showCrossing() {
    const crossings=(proof.crossing||[]).filter(r=>r && r.actor && [r.raw_start,r.raw_end,
      r.x_start,r.x_end,r.map_displacement_m].every(present));
    if(!crossings.length)return;
    $('motion').hidden=false;
    for(const row of crossings) {
      const block=dom('div',undefined,'track');
      const start=+row.raw_start, end=+row.raw_end;
      const header=dom('div',undefined,'line'), info=dom('div',undefined,'line');
      const times=dom('div',undefined,'endpoints');
      times.append(button(pad(start),()=>locate(chosen,start)),dom('span','→'),button(pad(end),()=>locate(chosen,end)));
      header.append(dom('strong',String(row.actor).toLowerCase()),times);
      const bar=dom('div',undefined,'movement'), segment=dom('i');
      const x1=+row.x_start, x2=+row.x_end;
      segment.style.left=100*Math.min(x1,x2)/480+'%';
      segment.style.width=100*Math.abs(x2-x1)/480+'%';
      segment.classList.toggle('reverse',x2<x1);
      bar.setAttribute('aria-hidden','true'); bar.append(segment);
      info.append(dom('span',fmt(x1,1)+' → '+fmt(x2,1)+' px'),
        dom('span','地图位移 '+fmt(+row.map_displacement_m)+' m'));
      block.append(header,bar,info);
      $('crossing').append(block);
    }
  }
  function setupProfiles() {
    const doc=window.sceneProfiles;
    if(doc?.frames!==199 || doc.fps!==10 || !Array.isArray(doc.variants))return;
    const variants=['minus','base','plus'].map(id=>doc.variants.find(v=>v?.id===id));
    if(!variants.every(v=>v?.path && present(v.peak_mps) && Array.isArray(v.rows) &&
      v.rows.length===doc.frames && v.rows.every((r,i)=>r?.raw===i && present(r.speed_mps) && present(r.delta_m))))return;
    const panel=$('profiles'), grid=$('profile-grid'), slider=$('profile-time'), play=$('profile-play');
    const last=doc.frames-1, peak=28;
    let position=peak, current, scheduled, running=false;
    $('profile-description').textContent='raw010–raw046 调速，raw028 速度差最大。之后保持相对原轨迹 ±'+
      fmt(Math.abs(variants[2].rows[last].delta_m))+' m 的纵向偏移。';
    function stop() {
      clearTimeout(scheduled); running=false;
      play.textContent='播放'; play.setAttribute('aria-pressed','false');
    }
    function close() {
      stop();
      current?.controller.abort(); current=null;
      for(const v of grid.querySelectorAll('video')){v.removeAttribute('src');v.load();}
      grid.replaceChildren(); delete grid.dataset.raw;
      grid.setAttribute('aria-busy','false');
    }
    function addVariant(variant,ctx) {
      const fig=dom('figure'), title=dom('figcaption'), video=dom('video'), info=dom('div',undefined,'profile-stats');
      fig.dataset.variant=variant.id;
      title.append(dom('strong',variant.label),dom('small',variant.id==='base'?'原始轨迹':
        '峰值速度差 '+signed(+variant.peak_mps)+' m/s'));
      video.preload='auto'; video.muted=true; video.playsInline=true;
      video.setAttribute('aria-label','a9 '+variant.label+' · 正前视原生');
      const speed=dom('strong'), offset=dom('strong');
      for(const [label,field] of [['速度',speed],['纵向偏移',offset]]) {
        const block=dom('span'); block.append(label,field); info.append(block);
      }
      fig.append(title,video,info); grid.append(fig);
      ctx.videos.push({video,speed,offset,variant});
      const ready=wait(video,'loadeddata',ctx.controller.signal).then(()=>{
        if(!video.videoHeight || !Number.isFinite(video.duration) || video.duration*doc.fps+.1<doc.frames)
          throw new Error('视频长度与清单不一致');
      });
      video.src='single/media/'+variant.path;
      return ready;
    }
    async function update(ctx) {
      if(!ctx || ctx.busy || ctx.error)return;
      ctx.busy=true; grid.setAttribute('aria-busy','true');
      let then;
      try {
        await ctx.ready;
        while(current===ctx) {
          const target=position;
          then=performance.now();
          await Promise.all(ctx.videos.map(({video})=>seekVideo(video,(target+.35)/doc.fps,ctx.controller.signal)));
          if(current!==ctx)return;
          if(position!==target)continue;
          for(const {speed,offset,variant} of ctx.videos) {
            speed.textContent=fmt(+variant.rows[target].speed_mps)+' m/s';
            offset.textContent=signed(+variant.rows[target].delta_m)+' m';
          }
          grid.dataset.raw=target;
          if(running)scheduled=setTimeout(()=>move(target===last?0:target+1,true),
            Math.max(0,1000/doc.fps/Number($('profile-rate').value)+then-performance.now()));
          break;
        }
      } catch(err) {
        if(current!==ctx)return;
        stop(); ctx.error=true;
        $('profile-error').textContent='速度对照加载失败，请折叠后重新打开。';
        $('profile-error').hidden=false;
        grid.hidden=true;
      } finally {
        ctx.busy=false;
        if(current===ctx)grid.setAttribute('aria-busy','false');
      }
    }
    function move(value,auto=false) {
      if(!current || current.error)return;
      if(!auto){pause();stop();}
      position=Math.max(0,Math.min(last,Math.round(value)));
      slider.value=position;
      $('profile-clock').textContent=pad(position)+' · '+timeString(position/doc.fps);
      slider.setAttribute('aria-valuetext',$('profile-clock').textContent);
      for(const b of $('profile-jump').children)b.setAttribute('aria-pressed',String(+b.dataset.raw===position));
      update(current);
    }
    panel.ontoggle=()=>{
      if(!panel.open || panel.hidden)return close();
      close(); pause(); grid.hidden=false; $('profile-error').hidden=true;
      current={controller:new AbortController(),videos:[]};
      current.ready=Promise.all(variants.map(v=>addVariant(v,current)));
      move(position);
    };
    for(const [n,label] of [[0,'首帧'],[10,'开始'],[peak,'峰值'],[46,'结束'],[last,'末帧']]) {
      const b=button(label+' · '+pad(n),()=>move(n));
      b.dataset.raw=n; $('profile-jump').append(b);
    }
    slider.oninput=()=>move(+slider.value);
    $('profile-prev').onclick=()=>move(position-1);
    $('profile-next').onclick=()=>move(position+1);
    play.onclick=()=>{
      if(running)return stop();
      if(!current || current.error)return;
      pause(); running=true; play.textContent='暂停'; play.setAttribute('aria-pressed','true');
      move(position===last?0:position+1,true);
    };
    panel.onkeydown=e=>{
      e.stopPropagation();
      if(!panel.open || e.target.matches('input,select') || e.ctrlKey || e.altKey || e.metaKey)return;
      if(e.key==='ArrowLeft' || e.key==='ArrowRight'){
        e.preventDefault(); move(position+(e.key==='ArrowLeft'?-1:1));
      }
    };
    return {stop,show(on){
      panel.hidden=!on;
      if(!on){panel.open=false;close();}
    }};
  }
  const profiles=setupProfiles();
  $('time').oninput=e=>seek(+e.target.value);
  $('prev').onclick=()=>seek(raw-1); $('next').onclick=()=>seek(raw+1);
  $('play').onclick=()=>{
    if(playing)return pause();
    profiles?.stop();
    playing=true; $('play').textContent='暂停'; $('play').setAttribute('aria-pressed','true');
    seek(raw>=end?start:raw+1,true);
  };
  $('zoom').onclick=()=>{
    const on=screen.classList.toggle('zoom');
    $('zoom').setAttribute('aria-pressed',String(on));
    $('zoom').textContent=on?'恢复全图':'同步放大';
  };
  document.addEventListener('visibilitychange',()=>{if(document.hidden){pause();profiles?.stop();}});
  document.addEventListener('keydown',e=>{
    if(e.target.matches('input,select') || e.metaKey || e.ctrlKey || e.altKey)return;
    if(e.key==='ArrowLeft'||e.key==='ArrowRight'){
      e.preventDefault(); seek(raw+(e.key==='ArrowLeft'?-1:1));
    } else if(e.code==='Space' && e.target===document.body){
      e.preventDefault(); $('play').click();
    }
  });
  setCase(chosen,true);
  if(profiles && chosen==='a9_speed' && location.hash==='#profiles')$('profiles').open=true;
  $('experiment').hidden=proof.experiment!==true;
  showAnchors();
  showCrossing();
})();
