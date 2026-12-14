// 离线DOM与实际文件路径验收；不代表浏览器布局验收。
const fs=require('fs'),path=require('path'),vm=require('vm'),assert=require('assert');
const report=path.resolve('deliverables/research/S1_fixed_reference_108_complete_20261205');
const main=path.resolve('deliverables/editable_abc_20261128/evaluation_ABC');
const complete=!process.argv.includes('--partial');
function surface(defaults={},saved=null){
 const nodes={},all=[];
 function el(tag,id='') {
  const n={tag,id,value:defaults[id]??'',children:[],dataset:{},style:{setProperty(){}},checked:false,textContent:'',
   append(...xs){for(const x of xs){this.children.push(...(x.tag==='fragment'?x.children:[x]));}if(this.id==='segment'&&this.children.length===1)this.value=this.children[0].value;},
   replaceChildren(...xs){this.children=[];if(this.id==='segment')this.value='';this.append(...xs);},
   click(){if(this.type==='checkbox'){this.checked=!this.checked;this.onchange?.();}else this.onclick?.();},
   dispatchEvent(){this.onchange?.();},scrollIntoView(){}};
  all.push(n);return n;
 }
 const storage=new Map(saved?[['worldsim.evaluation_ABC.selectedNodes.v1',JSON.stringify({version:1,selected:saved})]]:[]);
 const c=vm.createContext({window:{},document:{hidden:false,getElementById(id){return nodes[id]??=el('div',id)},createElement(tag){return el(tag)},createDocumentFragment(){return el('fragment')},addEventListener(){},querySelector(s){const k=s.match(/data-node="([^"]+)"/)[1];return all.find(n=>n.tag==='input'&&n.dataset.node===k)}},localStorage:{getItem:k=>storage.get(k),setItem:(k,v)=>storage.set(k,v)},setInterval(){return 1},clearInterval(){},Event:function(){},console});
 return {c,nodes,all};
}
const walk=n=>[n,...n.children.flatMap(walk)];
let images=0,views=0;
function paths(n,base){for(const im of walk(n).filter(x=>x.tag==='img')){assert(fs.existsSync(path.resolve(base,im.src)),im.src);images++;}}
function setupMain(saved){
 const s=surface({raw:'1',slider:'1',view:'joint',field:'',columns:'3','shadow-gain':'4'},saved);
 for(const name of ['datasets_extended_20261130.js','s1_dual_qwen_199.js','s1_locality_probe_57.js','s1_fixed_appearance_reference_19.js','s1_history_probe57_20261205.js','viewer_extended_20261130.js'])vm.runInContext(fs.readFileSync(path.join(main,name),'utf8'),s.c);
 return s;
}
const m=setupMain();
assert.deepStrictEqual(m.all.filter(x=>x.type==='checkbox'&&x.checked).map(x=>x.dataset.node),['GT','S1_10','S1_FIXED_REFERENCE19']);
const data=m.c.window.EXTENDED_ABC_DATA.datasets;
for(const name of ['S1_FIXED_REFERENCE19','S1_MATCHED_REFERENCE57','S1_LOCAL_HISTORY57']){
 m.nodes['select-none'].click();m.c.document.querySelector('input[data-node="'+name+'"]').click();
 const d=data[name];
 for(const raw of d.available_frames)for(const field of d.fields){
  const alpha=field==='a20_alpha';m.nodes.raw.value=String(raw);m.nodes.view.value=alpha?'a20':field;m.nodes.field.value=alpha?'_alpha':'';m.nodes.raw.onchange();paths(m.nodes.images,main);views++;
 }
 const missing=Array.from({length:199},(_,i)=>i).find(x=>!d.available_frames.includes(x));
 m.nodes.raw.value=String(missing);m.nodes.raw.onchange();assert.equal(walk(m.nodes.images).filter(x=>x.tag==='img').length,0);
}
assert.equal(data.S1_LOCAL_HISTORY57.available_frames.length,5);assert(data.S1_LOCAL_HISTORY57.title.includes('未通过'));
const restored=setupMain(['GT','A']);assert.deepStrictEqual(restored.all.filter(x=>x.type==='checkbox'&&x.checked).map(x=>x.dataset.node),['GT','A']);

if(complete)assert.equal(data.S1_FIXED_REFERENCE19.available_frames.length,131);
let target=[...Array(100).keys(),...Array.from({length:8},(_,i)=>112+i)];
if(complete)assert(target.every(x=>data.S1_FIXED_REFERENCE19.available_frames.includes(x)));
const html=fs.readFileSync(path.join(report,'index.html'),'utf8');assert(!/__\w+__/.test(html));
const r=surface({window:'opening',raw:'0',field:'joint'});vm.runInContext(html.match(/<script>([\s\S]*?)<\/script>/)[1],r.c);
if(!complete)target=JSON.parse(vm.runInContext('JSON.stringify(available)',r.c));
assert(target.every(x=>data.S1_FIXED_REFERENCE19.available_frames.includes(x)));
for(const win of ['opening','removal']){
 r.nodes.window.value=win;r.nodes.window.onchange();
 for(const raw of target.filter(x=>win==='opening'?x<100:x>=112))for(const field of ['joint','delete_a9','static','a20','a20_alpha']){
  r.nodes.raw.value=String(raw);r.nodes.field.value=field;r.nodes.raw.onchange();
  for(const name of ['c','n']){assert(fs.existsSync(path.resolve(report,r.nodes[name].src)),r.nodes[name].src);images++;}
  assert.equal(Number(r.nodes.raw.value),raw);views++;
 }
 r.nodes.next.click();r.nodes.prev.click();r.nodes.play.click();r.nodes.play.click();
}
if(complete)for(const win of ['opening','removal'])for(const field of ['joint','delete_a9']){
 const p=path.join(report,'videos',win+'_'+field+'.mp4');assert(fs.existsSync(p),p);
}
for(const match of html.matchAll(/\bsrc="([^"]+)"/g)){assert(fs.existsSync(path.resolve(report,match[1])),match[1]);}
const result={partial:!complete,offline_DOM_views:views,existing_image_requests:images,target_frames:target.length,baseline_pool_frames:data.S1_FIXED_REFERENCE19.available_frames.length,history_UI_frames:5,baseline_probe_frames:data.S1_MATCHED_REFERENCE57.available_frames.length,persistent_selection_passed:true,actual_Chrome_layout_verified:false};
fs.mkdirSync(path.join(report,'analysis'),{recursive:true});fs.writeFileSync(path.join(report,'analysis',complete?'page_validation.json':'page_validation.partial.json'),JSON.stringify(result,null,2));console.log(result);
