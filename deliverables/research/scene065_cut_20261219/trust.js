"use strict";
const $=id=>document.getElementById(id),fmt=(n,d=3)=>n==null?'—':Number(n).toFixed(d),raw=i=>'raw'+String(i).padStart(3,'0');
const tr=a=>'<tr>'+a.map(x=>'<td>'+x+'</td>').join('')+'</tr>';
const names=['原接口','等比裁剪','继承制动与转向','两项同时启用'],colors=['#74e3cc','#84baff','#ffc36b','#e6a6fb'];
const runs=Object.values(TRUST.live),series=runs.map(r=>r.series);
$('outcome').innerHTML=runs.map((x,j)=>tr(['<span style="color:'+colors[j]+'">'+names[j]+'</span>',raw(x.first['corner_over_line_m>0.0']),raw(x.first['center_over_line_m>0.0']),fmt(x.series[40][1])+' m',raw(x.contact.raw),fmt(x.contact.nominal_s)+' s'])).join('');
const a=TRUST.reference[0];
$('start').innerHTML=[['日志后轴',a.true_rear],['日志目标 · 平面后轴起算',a.planar_rear],['实拍输入',a.real_log_pose],['35K 闭环',a.live]].map(([n,x])=>tr([n,fmt(100*x[0],2)+' cm',fmt(x[1],2)+' m'])).join('');
$('controls').innerHTML=['日志原轨','跟踪日志路径','真值跟驰与车道保持','35K 闭环 · 原接口'].map((name,j)=>tr([name,fmt(j<3?Object.values(TRUST.controls)[j].common.right_lane_m:series[0][44][2])+' m',j===3?'<span class="bad">接触</span>':'未接触'])).join('');
$('dynamic').innerHTML=Object.entries({stream:'逐步反推重放',stream_delay1:'反推控制延迟 100 ms',stream_delay3:'反推控制延迟 300 ms',stream_delay5:'反推控制延迟 500 ms',forecast_hold:'冻结起点控制 · 独立预测',forecast_coast:'匀速直行 · 独立预测'}).map(([k,v])=>tr([v,...TRUST.dynamics[k].map(x=>fmt(x))])).join('');
$('history').innerHTML=[['原接口重复',TRUST.history.repeat],['官方预处理',TRUST.history.official],['官方批处理时间精度',TRUST.history.collated],['曝光实验重复',TRUST.time.repeat],['假设同时曝光',TRUST.time.rig_sync]].map(([n,x])=>tr([n,fmt(x.ade,4)+' m',fmt(x.right_mae*1000,2)+' mm'])).join('');
$('probe').innerHTML=Object.entries({repeat:'同图重复',zero_status:'外部自车状态置零',neutral_rear:'后三路归一化后置零',invalid_rear:'屏蔽后三路有效投影',cold:'清空全部历史'}).map(([k,v])=>tr([v,fmt(TRUST.probe[k],5)+' m'])).join('');
const hints={10:'接管时四组车速、位置和朝向一致。一秒规划都向右超过 10 厘米。',13:'四组航向相对日志的右偏都首次超过 0.5°。',18:'四组车心相对日志都首次右移超过 10 厘米。',31:'原接口的右侧车身首次越过车道分界。',50:'原接口的一秒规划在车身坐标中已向左 4.4 厘米，投到地图上仍向右 43.2 厘米。',54:'原接口和等比裁剪组在本步内与 a17 接触。',55:'继承控制的两组在本步内与 a17 接触。已结束的组不外推。'};
$('keys').innerHTML=Object.keys(hints).map(n=>'<button data-f="'+n+'">'+raw(n)+'</button>').join('');
function plot(){
 const t=+$('scrub').value,m=+$('axis').value,c=$('curves'),W=c.clientWidth,H=c.clientHeight,scale=window.devicePixelRatio||1;
 c.width=W*scale;c.height=H*scale;
 const b=c.getContext('2d');b.scale(scale,scale);b.font='12px system-ui';
 const y0=[0,0,-.5,0,5,-.75][m],y1=[0,2.6,2.5,6.5,12,1][m];
 const X=n=>44+(n-10)*(W-62)/45,Y=v=>H-29-(v-y0)*(H-46)/(y1-y0);
 const line=(x1,y1,x2,y2,color)=>{b.beginPath();b.moveTo(x1,y1);b.lineTo(x2,y2);b.strokeStyle=color;b.stroke()};
 b.lineWidth=1;b.fillStyle='#a6bfd5';b.textAlign='right';
 for(let i=0;i<=5;i++){let v=y0+(y1-y0)*i/5;line(44,Y(v),W-18,Y(v),'#24394a');b.fillText(fmt(v,2),38,Y(v)+4)}
 b.textAlign='center';
 for(let i=10;i<=55;i+=5){if(W<450&&i%10)continue;line(X(i),14,X(i),H-29,'#1b3142');b.fillText(String(i),X(i),H-8)}
 b.setLineDash([4,4]);line(X(t),8,X(t),H-26,'#dae6ef');b.setLineDash([]);
 const unit=m<=2?'m':m===4?'m/s':'°';
 $('cases').innerHTML=series.map((a,j)=>{
   const r=a[t-10];b.lineWidth=2.35;b.strokeStyle=colors[j];b.beginPath();
   for(const row of a)if(row[m]!=null)b.lineTo(X(row[0]),Y(row[m]));b.stroke();
   if(r&&r[m]!=null){b.beginPath();b.arc(X(t),Y(r[m]),4.5,0,Math.PI*2);b.fillStyle=colors[j];b.fill()}
   return '<div style="--accent:'+colors[j]+'"><b>'+names[j]+'</b><em>'+(r&&r[m]!=null?fmt(r[m],2)+' '+unit:'—')+'</em><small>'+(r?(t===runs[j].contact.raw?'接触 a17':'右偏航向 '+fmt(r[3],2)+'°'):'已结束')+'</small></div>'
 }).join('');
 $('at').textContent=raw(t);$('note').textContent=hints[t]||'原接口在 raw013 出现明确航向偏差，raw018 的车心右移超过 10 厘米。';
 for(const k of $('keys').children)k.setAttribute('aria-pressed',String(+k.dataset.f===t));
}
function seek(t){$('scrub').value=t;plot()}
$('keys').onclick=e=>{if(e.target.dataset.f)seek(e.target.dataset.f)};
$('curves').onclick=e=>seek(Math.round(10+45*(e.offsetX-44)/($('curves').clientWidth-62)));
$('axis').onchange=plot;$('scrub').oninput=plot;window.addEventListener('resize',plot);
let timer;function stop(){clearInterval(timer);timer=null;$('play').textContent='播放'}
$('play').onclick=()=>{if(timer)return stop();if(+$('scrub').value>=50)seek(10);$('play').textContent='暂停';timer=setInterval(()=>{seek(+$('scrub').value+1);if(+$('scrub').value===55)stop()},160)};plot();
