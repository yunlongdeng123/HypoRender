'use strict';
const $=id=>document.getElementById(id), R=RUN.rows, v=$('vid'), t=$('tick'), F=RUN.reports;
const num=(n,k=2)=>n==null?'—':n.toFixed(k), tag=i=>String(i).padStart(3,'0');
const labels={iou:'IoU 贪心',sort:'SORT',byte:'ByteTrack',byte_high:'ByteTrack · 仅高分'};
const cell=(x)=>'<td>'+x+'</td>', tr=xs=>'<tr>'+xs.map(cell).join('')+'</tr>';
const root='../../../_remote/scene065_cut_20261219/trackerlab/';
const sp=F.sparsedrive.actual, sv=F.sparsedrive.nine, vr=F.vad||{}, va=vr.actual||vr.probe;
const at75=R[15],st=at75.occ, uid=RUN.baseline, co=RUN.coverage;
const ink={a:'#67e6d0',b:'#ffc077',c:'#97bfff',d:'#e2a5fa'};
function cards(){
 const card=(color,label,main,note)=>'<article style="--ink:var(--'+color+')"><span>'+label+'</span><b>'+main+'</b><small>'+note+'</small></article>';
 $('cards').innerHTML=card('a','SparseDrive · 三维身份',sp.all.hits+' / '+sp.all.n,'同一 ID 7 · 平均中心误差 '+num(sp.all.mean_error_m)+' m')+
 card('b','UniAD · 三维匹配',uid.hits+' / '+uid.n,'raw040、045 及 075–095 未匹配')+
 card('c','VAD · 三维定位',va?va.all.hits+' / '+va.all.n:'待测',vr.actual?'完整历史':'四时刻 · 每次清空历史')+
 card('d','ST-P3 · raw075',st.vehicle+' / '+st.total+' 格','三前视 · 车身内车辆占据');
 $('rearPairs').innerHTML=RUN.rear.map(s=>{const r=R[s.raw/5];return tr(['<button data-raw="'+s.raw+'">raw'+tag(s.raw)+'</button>',s.front3.ahead,s.black6.ahead,s.changed_ahead,s.changed_a17+' / '+s.total_a17,num(r.occ.shift)+' → '+num(r.black_occ.shift)+' m'])}).join('');
 $('rearPairs').onclick=e=>{if(!e.target.dataset.raw)return;$('rear').checked=true;jump(+e.target.dataset.raw/5);$('bev').scrollIntoView({block:'center'})};
 const meta={'UniAD':['跟踪框、内部查询、占据','原回合 GPU 记录 · 20 步重新计分'],'VAD':['三维检测框，无持久 ID',va?'CPU · '+(vr.actual?'20 步连续':'4 次独立输入'):'待测'],
 'ST-P3':['当前车辆占据','CPU · 三摄 '+co.stp3+' 组，六摄 '+co.black+' 组'],'SparseDrive':['三维框与实例 ID','CPU · 连续 20 步'+(sv?'，替换组 16 步':'')]};
 $('bench').innerHTML=RUN.leaderboard.rows.map(r=>tr(['<a href="'+r.url+'">'+r.name+' ↗</a>','#'+r.rank+' · '+num(r.RC)+'%',...meta[r.name]])).join('');
 $('paired').innerHTML=tr(['UniAD · 跟踪查询分数',num(at75.uni.query_score,3),num(RUN.qwen.score,3),'两组均低于 0.35'])+
 (sv?tr(['SparseDrive · 实例 ID / 误差',sp.r75.id+' / '+num(sp.r75.error_m)+' m',(sv.r75.id??'—')+' / '+num(sv.r75.error_m)+' m',sv.equal?'前 15 步评分一致':'前 15 步有差异']):'')+
 (sv?tr(['SparseDrive · 首个半秒纵向位移',num(sp.r75.forward_05s,3)+' m',num(sv.r75.forward_05s,3)+' m','仅记录规划，未执行']):'')+
 tr(['SSDLite · 匹配框 IoU',...['actual','nine'].map(k=>num(RUN.assoc[k].iou.frames[15].iou,3)),'同一正前视检测器']);
 $('refs').innerHTML='<p><a href="'+root+'sparsedrive/README.md">SparseDrive</a>、<a href="'+root+'vad/README.md">VAD</a> 和 <a href="'+root+'stp3/README.md">ST-P3</a> 的配置与复现实验分别记录。三个新模型分别使用 SparseDrive Small Stage 2、VAD Base Stage 2 和 ST-P3 官方 nuScenes 权重。UniAD 为 v1.0.1。三维位置统一换至后轴原点，右为正 x，前为正 y。紫色轮廓为预测车辆格心的八连通区域凸包，面积统计使用原始格。</p><p>'+
 [['inputs.json','输入摘要'],['leaderboard.json','榜单快照'],['detections_checks.json','二维检测复验'],['sparsedrive/cpu_receipt.json','SparseDrive'],['vad/cpu_check.json','VAD 载入'],['stp3/rig_check.json','ST-P3 标定'],['rear_attention_test.json','UniAD 后摄屏蔽单测'],['stp3/cpu_stream_actual_3_probe_score.json','占据核验'],['README.md','复现说明']].map(([p,n])=>'<a href="'+root+p+'">'+n+' ↗</a>').join('　')+'</p>';
}
function assoc(){
 $('assoc').innerHTML=Object.entries(RUN.assoc[$('arm').value]).map(([k,v])=>tr([labels[k],v.all.matches+'/20',v.late.matches+'/8',v.late.same_id?'是':'否',num(v.late.mean_iou_on_hits,3),v.all.misses.map(tag).join(' · ')||'无'])).join('');
}
const pts=l=>l.map(p=>p.join(',')).join(' ');
function wire(d){
 const p=d.cube.pixels;
 let z='';
 for(let i=0;i<4;i++)for(const [a,b] of [[i,(i+1)%4],[i+4,(i+1)%4+4],[i,i+4]])z+='<line x1="'+p[a][0]+'" y1="'+p[a][1]+'" x2="'+p[b][0]+'" y2="'+p[b][1]+'"/>';
 return '<g fill="none" stroke="'+ink.a+'" stroke-width="1.45">'+z+'</g>';
}
function rect(b,col,dash){
 return b?'<rect x="'+b[0]+'" y="'+b[1]+'" width="'+(b[2]-b[0])+'" height="'+(b[3]-b[1])+'" fill="none" stroke="'+col+'" stroke-width="1.6" stroke-dasharray="'+dash+'"/>':'';
}
function overlay(){
 const i=+t.value,d=R[i],r=RUN.assoc.actual[$('algo').value].frames[i];
 $('overlay').innerHTML=($('cube').checked?wire(d):'')+($('anno').checked?rect(d.uni.roi,ink.c,'5 3'):'')+($('det').checked?rect(r.box,'#fff',''):'');
}
function bev(d){
 const xy=([x,y])=>[136+x*12.1,345-y*12.1], pos=z=>xy(z).join(' ');
 let s='';
 function line(x,y,u,w){s+='<path stroke="#2c4154" stroke-width=".75" d="M'+x+' '+y+' L'+u+' '+w+'"/>'}
 function text(x,y,txt,fill='#8fa8bf'){s+='<text x="'+x+'" y="'+y+'" font-size="10.5" fill="'+fill+'">'+txt+'</text>'}
 function poly(p,col,style='',fill='none'){if(p.length>=3)s+='<polygon points="'+p.map(pos).join(' ')+'" stroke="'+col+'" stroke-width="1.45" fill="'+fill+'" '+style+'/>'}
 function dot(p,col,k){if(!p)return;let [x,y]=xy(p);s+='<circle cx="'+x+'" cy="'+y+'" r="3.1" fill="'+col+'"/>';if(k)text(x+7,y+3,k,col)}
 for(let i=-8;i<10;i+=2){let x=xy([i,0])[0];line(x,7,x,346)}
 for(let i=0;i<30;i+=5){let y=xy([0,i])[1];line(27,y,258,y);text(5,y+4,i+'')}
 text(116,361,'自车 ↑','#daeafa');
 for(const reg of d.occ?.regions||[]){poly(reg.hull,ink.d,'',ink.d+'42');dot(reg.center,ink.d)}
 $('rearHint').textContent=d.black_occ?' · 红色虚线':' · 限四个时刻';
 $('rear').disabled=!d.black_occ;
 if($('rear').checked&&d.black_occ)for(const reg of d.black_occ.regions)poly(reg.hull,'#ff8d91','stroke-dasharray="3 2"');
 poly(d.truth,ink.c,'stroke-dasharray="4 2"',ink.c+'15');poly(d.cube.bev,ink.a);
 const mid=d.cube.bev.reduce((a,b)=>[a[0]+b[0]/4,a[1]+b[1]/4],[0,0]);
 dot(mid,ink.a,'ID 7');if(d.query)dot(d.query,ink.b,'');
 dot(d.vad_actual_xy||d.vad_probe_xy,'#fff','VAD');
 text(33,18,'● UniAD 查询',ink.b);text(155,18,'● SparseDrive',ink.a);
 $('bev').innerHTML=s;
}
function facts(d){
 const u=d.uni,sp=d.sparse,q=d.vad_actual||d.vad_probe,h=d.occ;
 const block=(cl,n,val,more)=>'<div class="fact"><div class="line"><span>'+n+'</span><strong class="'+cl+'">'+val+'</strong></div><p>'+more+'</p></div>';
 const id=u.hit?'ID '+u.id:'未匹配',status=q?(q.hit?'匹配':'未匹配'):'未测';
 const ratio=z=>z.vehicle+'/'+z.total+' 格';
 $('facts').innerHTML=block('a','SparseDrive','ID '+sp.id,'分数 '+num(sp.score,3)+'　中心误差 '+num(sp.error_m)+' m')+
 block('b','UniAD',id,'查询分数 '+num(u.query_score,3)+'　中心误差 '+num(u.query_error)+' m<br>占据 '+u.occ.join('/')+' 格')+
 block('c','VAD',status,q?('最近候选分数 '+num(q.nearest_score,3)+'　误差 '+num(q.nearest_m)+' m'):'本时刻没有独立探针')+
 block('d','ST-P3',h?ratio(h):'未测',h?'质心纵向偏差 '+num(h.shift)+' m'+(d.black_occ?'<br>补三路黑图后 '+ratio(d.black_occ):''):'需要两次历史观测');
}
function bars(){
 let h='<span>raw</span>';
 function button(r,label,cls,tip){return '<button data-i="'+r.raw/5+'" class="'+cls+'" title="raw'+tag(r.raw)+' · '+tip+'">'+label+'</button>'}
 R.forEach(r=>h+=button(r,tag(r.raw),'','跳转'));
 const options={'SparseDrive':r=>r.sparse,'UniAD':r=>r.uni,'VAD':r=>r.vad_actual||r.vad_probe};
 for(const [name,fn] of Object.entries(options)){
   h+='<span>'+name+'</span>';
   R.forEach(r=>{const a=fn(r);h+=button(r,a?(a.hit?(a.id??'✓'):'×'):'·',!a?'':a.hit?'on':'off',a?(a.hit?'匹配，误差 '+num(a.error_m)+' m':'未匹配'):'未测')});
 }
 h+='<span>ST-P3 · 格数</span>';R.forEach(r=>h+=button(r,r.occ?.vehicle??'·',r.occ?(r.occ.vehicle?'on':'off'):'',r.occ?r.occ.vehicle+'/'+r.occ.total:'未测'));
 for(const k of ['iou','sort','byte']){
   h+='<span>'+labels[k]+'</span>';R.forEach((r,i)=>{const a=RUN.assoc.actual[k].frames[i];h+=button(r,a.id??'×',a.id!=null?'on':'off',a.id!=null?'ID '+a.id+' · IoU '+num(a.iou):'未匹配')});
 }
 $('bars').innerHTML=h;
 $('bars').onclick=e=>{if(e.target.dataset.i!=null)jump(+e.target.dataset.i)};
}
function paint(){
 const i=+t.value,d=R[i];
 $('stamp').textContent='raw'+tag(d.raw)+' · '+(d.raw/10).toFixed(1)+' s';
 $('speed').textContent='自车 '+num(d.speed)+' m/s　纵向净距 '+num(d.gap)+' m';
 $('step').textContent=(i+1)+' / 20';$('source').textContent=d.raw>=60?'清路面 + ReCam':'35K · 清路面';
 document.querySelectorAll('#bars button').forEach(e=>e.toggleAttribute('data-here',+e.dataset.i===i));
 if(v.readyState>=1){v.currentTime=d.raw/10+.075}
 overlay();bev(d);facts(d);
}
let timer;
function stop(){clearInterval(timer);timer=null;$('play').textContent='播放'}
function jump(i){stop();t.value=i;paint()}
$('next').onclick=()=>jump(+t.value+1);$('prev').onclick=()=>jump(+t.value-1);t.oninput=()=>jump(+t.value);
$('play').onclick=()=>{if(timer){stop();return}if(+t.value===19)jump(0);$('play').textContent='暂停';timer=setInterval(()=>{if(+t.value===19)stop();else{t.value=+t.value+1;paint()}},500)};
for(const id of ['cube','anno','det','algo'])$(id).onchange=()=>{if(id==='algo')$('det').checked=true;overlay()};
$('arm').onchange=assoc;$('rear').onchange=()=>bev(R[+t.value]);
v.onloadedmetadata=paint;v.onerror=()=>{$('fallback').hidden=false;$('overlay').style.display='none'};
if(v.error)v.onerror();
cards();assoc();bars();paint();
