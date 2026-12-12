'use strict';
(() => {
  const $ = id => document.getElementById(id);
  const study = window.STUDY;
  const motion = window.matchMedia('(prefers-reduced-motion: reduce)');
  const film = $('film'), screen = $('screen'), time = $('time');
  const clips = study.video_study.clips;
  let clip = clips[0], wantsPlay = !motion.matches, visible = true, loading = true;
  const streams = new Map();
  async function loadClip(selected) {
    // A fully buffered clip can seek by frame even on hosts without byte-range requests.
    const path = 'assets/gallery/'+selected.id+'.mp4?v=syn13';
    loading = true;
    time.disabled = true;
    film.pause();
    screen.classList.remove('ready');
    try {
      if (!streams.has(path)) {
        const src = location.protocol === 'file:' ? path : fetch(path).then(r => {
          if (!r.ok) throw new Error('Clip unavailable');
          return r.blob();
        }).then(blob=>URL.createObjectURL(blob));
        streams.set(path,src);
      }
      const src = await streams.get(path);
      if (clip !== selected) return;
      film.src = src;
    } catch {
      streams.delete(path);
      if (clip !== selected) return;
      film.src = path;
    }
    loading = false;
    film.load();
    syncPlayback();
  }
  const contexts = [...screen.querySelectorAll('canvas')].map(c => c.getContext('2d', {alpha:false}));
  function press(el) {
    for (const button of el.parentElement.querySelectorAll('button'))
      button.setAttribute('aria-pressed', String(button === el));
  }
  const padded = n => String(n).padStart(3, '0');
  function showIndex(t) {
    const i = Math.min(clip.frame_count - 1, Math.max(0, Math.floor(t * clip.fps + .0001)));
    time.value = i;
    time.style.setProperty('--at', 100*i/(clip.frame_count-1)+'%');
    $('frame').textContent = '第 '+padded(clip.frame_range_inclusive[0]+i)+' 帧';
    time.setAttribute('aria-valuetext', $('frame').textContent);
  }
  function draw(t) {
    if (loading || film.readyState < 2 || film.seeking || film.videoWidth !== 1664) return;
    time.disabled = false;
    contexts.forEach((ctx,i)=>ctx.drawImage(film,832*i,0,832,480,0,0,832,480));
    showIndex(t);
    screen.classList.add('ready');
  }
  function playLabel() {
    const label = film.paused ? '播放' : '暂停';
    $('play').setAttribute('aria-label',label);
    $('play').title = label;
    $('play').querySelector('path').setAttribute('d',film.paused ? 'M6 3 21 12 6 21z' : 'M5 4h5v16H5zM14 4h5v16h-5z');
  }
  function syncPlayback() {
    if (!loading && wantsPlay && visible && !document.hidden) film.play().catch(playLabel);
    else film.pause();
    playLabel();
  }
  for (const event of ['play','pause','error']) film.addEventListener(event,playLabel);
  for (const event of ['loadeddata','seeked','pause']) film.addEventListener(event,()=>draw(film.currentTime));
  if (film.requestVideoFrameCallback) {
    function render(_, meta) {
      draw(meta.mediaTime);
      film.requestVideoFrameCallback(render);
    }
    film.requestVideoFrameCallback(render);
  } else {
    film.addEventListener('play', function tick(){
      if (!film.paused) { draw(film.currentTime); requestAnimationFrame(tick); }
    });
  }
  $('play').onclick = () => { wantsPlay = film.paused; syncPlayback(); };
  time.oninput = () => {
    wantsPlay = false;
    const i = Number(time.value);
    syncPlayback();
    film.currentTime = (i+.15)/clip.fps;
    showIndex((i+.15)/clip.fps);
  };
  for (const button of document.querySelectorAll('[data-clip]')) {
    button.onclick = () => {
      const next = clips[Number(button.dataset.clip)];
      if (clip === next) return;
      press(button);
      clip = next;
      time.max = clip.frame_count-1;
      showIndex(0);
      ['keep','remove'].forEach(k=>screen.querySelector('.'+k+' img').src='assets/gallery/'+clip.id+'-'+k+'.webp?v=syn13');
      function startGallery(){
    if ('IntersectionObserver' in window) {
      const load = new IntersectionObserver(([entry])=>{
        if(entry.isIntersecting){load.disconnect();if(!film.getAttribute('src')&&!streams.size)loadClip(clip);}
      },{rootMargin:'350px'});
      load.observe(screen);
    } else loadClip(clip);
  }
  startGallery();
    };
  }
  for (const button of document.querySelectorAll('[data-mode]')) {
    button.onclick = () => {
      press(button);
      screen.dataset.view = button.dataset.mode;
      $('split').hidden = screen.dataset.view !== 'wipe';
    };
  }
  $('split').oninput = () => screen.style.setProperty('--split',$('split').value+'%');
  document.addEventListener('visibilitychange', syncPlayback);
  if ('IntersectionObserver' in window) {
    new IntersectionObserver(([entry])=>{
      visible = entry.isIntersecting;
      syncPlayback();
    }).observe(screen);
  }
  function startGallery(){
    if ('IntersectionObserver' in window) {
      const load = new IntersectionObserver(([entry])=>{
        if(entry.isIntersecting){load.disconnect();if(!film.getAttribute('src')&&!streams.size)loadClip(clip);}
      },{rootMargin:'350px'});
      load.observe(screen);
    } else loadClip(clip);
  }
  startGallery();

  // The chart uses measured distances from an independent paired driving experiment.
  const feedback=study.feedback_study, brake=feedback.brake_test;
  const values=brake.rear_xy_distances_m, tick=$('tick'), dt=feedback.sample_period_s;
  const peak=values.indexOf(Math.max(...values));
  tick.max=values.length-1;
  const path=values.map((v,i)=>(i?'L':'M')+(800*i/(values.length-1))+' '+(150-v*100)).join(' ');
  $('curve').setAttribute('d',path);
  $('shade').setAttribute('d',path+' L800 150 H0 Z');
  $('peak').textContent=values[peak].toFixed(3);
  $('story').textContent='自车在 1.5 秒时开始以 −3 m/s² 制动。后车位置在 '+brake.first_rear_response_s+' 秒时开始分化，差值在 '+brake.peak_time_s+' 秒时达到峰值。';
  $('gap').textContent=feedback.baseline_final_gap_m.toFixed(2)+' m';
  $('bullet').textContent=study.streetworld_bullet_crosscheck.peak_xy_difference_m.toFixed(3)+' m';
  function update(i){
    tick.value=i;
    $('cursor').style.left=100*i/(values.length-1)+'%';
    $('cursor').firstElementChild.style.top=(1-values[i]/1.5)*100+'%';
    const text=(i*dt).toFixed(1)+' s  ·  '+values[i].toFixed(3)+' m';
    $('delta').textContent=text;
    tick.setAttribute('aria-valuetext',text);
  }
  update(peak);
  let interval;
  function stop() {
    clearInterval(interval);
    interval=null;
    $('replay').textContent='播放曲线';
  }
  tick.oninput=()=>{stop(); update(Number(tick.value));};
  $('replay').onclick=()=>{
    if(interval) return stop();
    update(0);
    $('replay').textContent='暂停曲线';
    interval=setInterval(()=>{
      const next=Number(tick.value)+1;
      update(next);
      if(next===values.length-1) stop();
    },dt*1000);
  };
  document.querySelector('.extra').addEventListener('toggle',e=>{if(!e.target.open)stop()});
  const nav=[...document.querySelectorAll('nav a')];
  const allSections=nav.map(link=>document.querySelector(link.hash));
  function active(){
    const end=window.scrollY+innerHeight>=document.documentElement.scrollHeight-5;
    const k=end ? nav.length-1 : Math.max(0,allSections.filter(s=>s.getBoundingClientRect().top<innerHeight*.35).length-1);
    nav.forEach((link,i)=>link.classList.toggle('active',k===i));
  }
  active();
  addEventListener('scroll',active,{passive:true});
  addEventListener('resize',active);
  const redirects={'#comparison':'editing','#closed-loop':'drive','#recam':'editing','#main':'project'};
  if (redirects[location.hash]) $(redirects[location.hash]).scrollIntoView();
})();
