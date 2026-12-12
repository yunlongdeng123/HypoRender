'use strict';
(() => {
  const $ = id => document.getElementById(id);
  const study = window.STUDY;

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
