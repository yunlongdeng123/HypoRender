(() => {
  'use strict';
  const base = new URL('.', document.currentScript.src);
  const cameras = [['front_left', '左前视'], ['front', '正前视'], ['front_right', '右前视']];
  const stageNames = {native:'35K 原生完整画幅',native_recam_crop:'35K · ReCam 同视场裁剪',recam:'ReCam 保留 a9',actual:'实拍参考',delete_native:'原生删除 a9',delete_qwen:'Qwen 双层合成',delete_recam:'最终 ReCam',delete_qwen_background:'Qwen 静态层',delete_qwen_foreground:'Qwen a20 车辆层'};
  const pad = n => String(n).padStart(3,'0');
  const phaseNames = {prepared:'准备完成',preparing:'准备中',running:'运行中',queued:'已排队',complete:'已完成',completed:'已完成',pending:'待执行',failed:'待修复',needs_repair:'待修复',waiting_dependency:'等待前置',preparing_entry:'入口准备',engineering_smoke:'工程 smoke',formal:'正式推理'};
  const phaseText = phase => phaseNames[phase] || phase || '未读取队列快照';
  const panels = (kind, entries) => `<div class="s1r-frames" data-role="${kind}">${entries.map(([key,label]) => `<figure data-panel="${key}"><figcaption><span>${label}</span><small></small></figcaption><div class="s1r-image"><span class="s1r-missing">待生成</span><img hidden alt=""></div></figure>`).join('')}</div>`;

  for (const host of document.querySelectorAll('[data-s1-recam199-viewer]')) {
    host.classList.add('s1r');
    host.innerHTML = `<div class="s1r-head"><div><p class="s1r-kicker">SCENE-065 · 原机位 · 0 m</p><h2>三摄原机位 · 199 时刻</h2></div><span class="s1r-state" data-role="phase">未读取队列快照</span></div>
      <p class="s1r-meta" data-role="meta"></p>
      <div class="s1r-tools"><label>图像来源 <select data-role="method" aria-label="三摄图像来源"></select></label><a data-role="report" href="${new URL('index.html',base)}">本轮完整报告</a></div>
      ${panels('three',cameras)}
      <div class="s1r-timeline"><button data-role="prev" type="button">上一帧</button><button data-role="play" type="button" aria-pressed="false">播放</button><input data-role="seek" type="range" min="0" max="198" value="119" step="1" aria-label="三摄与前视编辑同 raw 时间轴"><button data-role="next" type="button">下一帧</button></div>
      <p class="s1r-readout"><output data-role="clock"></output><span data-role="available" role="status"></span></p>
      <p class="s1r-note">原生完整画幅 480×320；ReCam 与其原生裁剪条件为相同的 832×480 视场。</p>
      <div class="s1r-edit-head"><h3>正前视 · 删除 a9</h3><label>Qwen 分层 <select data-role="layer" aria-label="Qwen分层预览"><option value="delete_qwen">双层合成</option><option value="delete_qwen_background">静态层</option><option value="delete_qwen_foreground">a20 车辆层</option></select></label></div>
      ${panels('edit',[['delete_native','原生删除 a9'],['delete_qwen','固定参考 Qwen · 双层'],['delete_recam','最终 ReCam']])}
      <p class="s1r-note">左右前视删车：待开展。</p>
      <div class="s1r-footer" data-role="movies" aria-label="正式199帧视频"></div>
      <div class="s1r-jobs"><table><thead><tr><th>阶段</th><th>本机可查图片</th><th>执行状态</th></tr></thead><tbody data-role="jobs"></tbody></table></div>
      <div class="s1r-flow" role="img" aria-label="199时刻三摄原机位输入经过35K渲染及两个121帧ReCam窗口，输出三摄逐帧预览；前视删除 a9 经过固定参考Qwen双层合成与ReCam，输出前视编辑预览">
       <div class="s1r-flow-row"><div class="s1r-node">199 时刻 × 三摄<small>原机位标定与实拍参考</small></div><span class="s1r-arrow">→</span><div class="s1r-node">分层高斯场 · 35K<small>原生保留 a9 渲染</small></div><span class="s1r-arrow">→</span><div class="s1r-node">ReCamDriving<small>0–120 / 78–198 两窗</small></div><span class="s1r-arrow">→</span><div class="s1r-node">三摄 × 199 帧<small>raw98 / 99 固定切换</small></div></div>
       <div class="s1r-flow-row"><div class="s1r-node">正前视 · 删除 a9<small>原生静态与 a20 分层</small></div><span class="s1r-arrow">→</span><div class="s1r-node">原 C 方案 · Qwen<small>双层固定外观参考</small></div><span class="s1r-arrow">→</span><div class="s1r-node">ReCamDriving<small>原机位前视</small></div><span class="s1r-arrow">→</span><div class="s1r-node">199 帧编辑预览<small>与三摄共用 raw 时间轴</small></div></div>
      </div><div class="s1r-footer"><span>10 Hz · raw000–198</span><a href="https://github.com/yunlongdeng123/Motion-Proj/tree/research/worldsim-v9-layered-diffusion-editing">指定发布分支</a><a href="https://github.com/yunlongdeng123/Motion-Proj/blob/5d2b3c923ddc1be50a1cdd36a61328682af6f9ee/deliverables/research/S1_front3_vehicle_box_only_20261210/continuation/video_review.html">历史独立试验：右移 1 m / 121 帧</a></div>`;
    const el = role => host.querySelector(`[data-role="${role}"]`);
    let data, raw=119, stage='native', playing=false, timer=0, drawId=0, initialized=false;
    const cache=new Map();
    const rowFor=(stage,camera)=>data?.images?.[stage]?.[camera]?.[raw];
    function imageFor(row) {
      const url = new URL(row.file,base).href;
      if (!cache.has(url)) {
        const image=new Image(); image.decoding='async'; image.src=url;
        const pending=image.decode().then(()=>image).catch(error=>{cache.delete(url);throw error;});
        cache.set(url,pending);
        if(cache.size>36) cache.delete(cache.keys().next().value);
      }
      return cache.get(url);
    }
    function clearPanel(panel,message) {
      const img=panel.querySelector('img');img.hidden=true;img.removeAttribute('src');img.alt='';
      panel.querySelector('.s1r-missing').textContent=message;
      panel.querySelector('.s1r-missing').hidden=false;
      delete panel.dataset.raw;delete panel.dataset.file;delete panel.dataset.sha256;
      panel.dataset.state='unavailable';
    }
    async function drawPanel(panel,key,camera,token) {
      const row=rowFor(key,camera);
      panel.querySelector('small').textContent=stageNames[key] || key;
      clearPanel(panel,row ? '载入中' : `待生成 · raw${pad(raw)}`);
      if(!row) return;
      try {
        const image=await imageFor(row);
        if(token!==drawId) return;
        if(image.naturalWidth!==row.width || image.naturalHeight!==row.height) throw Error('图幅与清单不符');
        const img=panel.querySelector('img');img.src=image.src;img.alt=`${stageNames[key]} · ${camera} · raw${pad(raw)}`;
        img.hidden=false;panel.querySelector('.s1r-missing').hidden=true;
        panel.dataset.state='ready';panel.dataset.raw=String(raw);panel.dataset.stage=key;panel.dataset.file=row.file;panel.dataset.sha256=row.sha256;
      } catch(error) {if(token===drawId)clearPanel(panel,`读取失败 · raw${pad(raw)}`);}
    }
    async function draw(next) {
      raw=Math.max(0,Math.min(198,next));const token=++drawId;
      el('seek').value=String(raw);el('prev').disabled=raw===0;el('next').disabled=raw===198;
      host.dataset.requestedRaw=String(raw);delete host.dataset.raw;
      el('clock').textContent=`raw${pad(raw)} · ${(raw/10).toFixed(1)} 秒 · ${raw%5===4?'留出时刻':'拟合时刻'}`;
      const renders=cameras.map(([camera])=>drawPanel(host.querySelector(`[data-role="three"] [data-panel="${camera}"]`),stage,camera,token));
      for(const panel of host.querySelectorAll('[data-role="edit"] figure')) {
        const key=panel.dataset.panel==='delete_qwen'?el('layer').value:panel.dataset.panel;
        renders.push(drawPanel(panel,key,'front',token));
      }
      await Promise.all(renders);
      if(token!==drawId)return false;
      host.dataset.raw=String(raw);host.dataset.stage=stage;
      const available=cameras.filter(([camera])=>rowFor(stage,camera)).length;
      el('available').textContent=`${stageNames[stage]} · 当前 ${available} / 3 摄有图片`;
      return true;
    }
    function stop(){playing=false;clearTimeout(timer);el('play').textContent='播放';el('play').setAttribute('aria-pressed','false');}
    function tick(){if(!playing||raw>=198){stop();return;}timer=setTimeout(async()=>{if(playing&&await draw(raw+1)&&playing)tick();},100);}
    function refresh() {
      data=window.S1Recam199Data;if(!data)return;
      el('phase').textContent=phaseText(data.state?.phase);
      const stamp=data.state?.updated_at_sgt || '未读取远端快照';
      el('meta').textContent=`分层高斯场（S1）· 35K · 权重 ${data.contract.checkpoint_sha256.slice(0,12)}… · 更新 ${stamp}`;
      el('movies').replaceChildren(...(data.artifacts || []).filter(item=>item.frames===199).map(item=>{
        const link=document.createElement('a');
        const label=cameras.find(([key])=>key===item.camera)?.[1] || item.camera;
        link.href=new URL(item.file,base);
        link.textContent=`${label}${item.stage==='delete_recam'?'删 a9':''} · 正式 199 帧视频`;
        return link;
      }));
      const method=el('method');method.replaceChildren();
      for(const key of ['native','native_recam_crop','recam','actual']) {
        const count=data.counts[key]||0;const option=new Option(`${stageNames[key]} · ${count} / 597`,key);
        option.disabled=count===0;method.add(option);
      }
      if(!initialized){stage=data.preferred||'native';initialized=true;}
      if(!(data.counts[stage]>0))stage='native';method.value=stage;
      for(const option of el('layer').options)option.disabled=!(data.counts[option.value]>0);
      el('jobs').replaceChildren();
      const jobs=[['原机位 · 原生35K','native',597],['ReCam · 真实smoke','recam_smoke',0],['原机位 · 三摄ReCam','recam',597],['前视 · 原生删除 a9','delete_native',199],['Qwen · 真实smoke','qwen_smoke',0],['前视 · 固定参考Qwen双层','delete_qwen',199],['前视 · 最终ReCam','delete_recam',199]];
      for(const [name,key,total] of jobs) {
        const tr=document.createElement('tr');const count=data.counts[key]||0;
        const detail=data.job_status?.[key] || (key==='native'&&count===total?'complete':null);
        for(const value of [name,total?`${count} / ${total}`:'—',phaseText(detail||'pending')]){const td=document.createElement('td');td.textContent=value;tr.append(td);}
        el('jobs').append(tr);
      }
      draw(raw);
    }
    el('method').onchange=()=>{stop();stage=el('method').value;draw(raw);};el('layer').onchange=()=>{stop();draw(raw);};
    el('seek').oninput=()=>{stop();draw(Number(el('seek').value));};el('prev').onclick=()=>{stop();draw(raw-1);};el('next').onclick=()=>{stop();draw(raw+1);};
    el('play').onclick=async()=>{if(playing){stop();return;}if(raw===198)await draw(0);playing=true;el('play').textContent='暂停';el('play').setAttribute('aria-pressed','true');tick();};
    window.addEventListener('s1-recam199-data',refresh);refresh();
  }
  // Refresh only the generated data script; retain the selected raw and controls.
  setInterval(()=>{const script=document.createElement('script');script.src=new URL(`data.js?t=${Date.now()}`,base);script.onload=script.onerror=()=>script.remove();document.head.append(script);},30000);
})();
