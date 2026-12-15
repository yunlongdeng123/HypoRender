"use strict";
(() => {
  // The log and the intervention share this map, clock and fixed projection.
  // Canvas X points right. Canvas Y is the negative of forward metres.
  const data=window.SCENE_BEV;
  const W=832, H=480, TOP=56, BOTTOM=428, DIV=250;
  const mint="#63efce", gold="#ffbf68", coral="#ff8d83", text="#ecf5fb", dim="#9eb4c9";
  const nameOf=id=>id==="ego"?"自车":id;
  const color=id=>id==="ego"?mint:id==="a9"?gold:id==="a3"?coral:"#88a7c4";
  const always=["ego","a9","a3","a20","a0","a7","a13","a17"];
  const cars=data ? Object.keys(data.actors).filter(k=>data.actors[k].kind==="car") : [];
  const people=data ? Object.keys(data.actors).filter(k=>data.actors[k].kind==="pedestrian") : [];
  const maps=new Map();

  function panel(left,right,x,y,s) {
    const px=u=>(left+right)/2+(u-x)*s;
    const py=v=>(TOP+BOTTOM)/2-(v-y)*s;
    return {left,right,px,py,s,y,small:left===0};
  }
  const full=panel(0,DIV,0,-23,3.8);
  // Both rows use these identical, immutable extents, including at raw000.
  const creep=panel(DIV,W,1,5,11.6);
  const deletion=panel(DIV,W,1,-3,9.3);
  const stop=panel(DIV,W,1,-17.5,6);
  const side=panel(DIV,W,1,-13.9,6.8);
  function line(g,x1,y1,x2,y2,stroke,w=1) {
    g.beginPath();g.moveTo(x1,y1);g.lineTo(x2,y2);
    g.strokeStyle=stroke;g.lineWidth=w;g.stroke();
  }
  function label(g,str,x,y,size,fill,align="left",weight=600) {
    g.font=weight+" "+size+'px "Segoe UI","Microsoft YaHei",sans-serif';
    g.textAlign=align;g.textBaseline="middle";g.fillStyle=fill;g.fillText(str,x,y);
  }
  function shape(g,x,y,w,h,r,fill,stroke=null,border=1) {
    g.beginPath();g.roundRect(x,y,w,h,r);
    if (fill) {g.fillStyle=fill;g.fill();}
    if (stroke) {g.strokeStyle=stroke;g.lineWidth=border;g.stroke();}
  }
  function backdrop(p) {
    if (maps.has(p)) return maps.get(p);
    const bg=document.createElement("canvas");
    bg.width=W;bg.height=H;
    const g=bg.getContext("2d");
    function path(points,close) {
      g.moveTo(p.px(points[0][0]),p.py(points[0][1]));
      for(let j=1;j<points.length;j++) g.lineTo(p.px(points[j][0]),p.py(points[j][1]));
      if(close) g.closePath();
    }
    g.fillStyle="#0e1b29";g.fillRect(0,0,W,H);
    g.beginPath();
    for(const ring of data.map.road) path(ring,true);
    g.fillStyle="#203246";g.fill("evenodd");
    for(let i=-80;i<=40;i+=p.small?10:5) {
      line(g,p.px(i),TOP,p.px(i),BOTTOM,"#839db118");
      line(g,p.left,p.py(i),p.right,p.py(i),"#839db118");
    }
    for(const [kind,type,pts] of data.map.lines) {
      const walk=kind==="crosswalk";
      g.beginPath();path(pts,walk);
      if(walk){g.fillStyle="#adcdea1b";g.fill();}
      g.lineWidth=p.small?1:kind==="road_edge"?2.6:1.8;
      g.setLineDash(type.includes("BROKEN")?[2.2*p.s,3.8*p.s]:[]);
      g.strokeStyle=kind==="road_edge"?"#658298":type.includes("YELLOW")?"#bf9650":walk?"#445e75":"#536d85";
      g.stroke();
    }
    maps.set(p,bg);
    return bg;
  }

  function position(id,i,op) {
    const v=data.actors[id].poses[i];
    if (!v || op?.target!==id) return v;
    if (op.kind==="delete") return null;
    const d=op.rows[i];
    return [v[0]+d[0], v[1]+d[1], v[2]];
  }
  function trail(g,p,id,raw,op,future) {
    let start=true;
    g.beginPath();
    for(let i=future?raw:0;i<=(future?198:raw);i++) {
      const xy=position(id,i,op);
      if(!xy){start=true;continue;}
      const x=p.px(xy[0]),y=p.py(xy[1]);
      if(start) g.moveTo(x,y); else g.lineTo(x,y);
      start=false;
    }
    g.setLineDash(future?(p.small?[5,5]:[10,8]):[]);
    g.lineJoin="round";
    g.strokeStyle=color(id)+(future?"b8":"dd");
    g.lineWidth=p.small?2.5:4;
    g.stroke();g.setLineDash([]);
  }
  function car(g,p,id,xy,ghost=false) {
    const [x,y,theta]=xy;
    const [length,width]=data.actors[id].size;
    const w=width*p.s,h=length*p.s;
    const c=color(id), key=["ego","a3","a9"].includes(id);
    if(p.px(x)<p.left-h || p.px(x)>p.right+h || p.py(y)<TOP-h || p.py(y)>BOTTOM+h) return;
    g.save();g.translate(p.px(x),p.py(y));g.rotate(theta);
    if(ghost){
      g.setLineDash([4,4]);
      shape(g,-w/2,-h/2,w,h,3,null,"#fbfdffd4",1.6);
    } else {
      shape(g,-w/2,-h/2,w,h,Math.min(5,w*.2),key?c:"#5d7993","#091420",p.small?1.2:1.8);
      if(!p.small){
        shape(g,-w*.37,-h*.29,w*.74,h*.18,2,"#101e31b5");
        shape(g,-w*.37,h*.18,w*.74,h*.12,1.5,"#101e31b5");
        line(g,-w*.29,-h*.41,w*.29,-h*.41,key?"#ffffffdd":"#b7cbe0",2);
      } else if(key) line(g,-w*.31,-h*.2,w*.31,-h*.2,"#0e2939",2.5);
    }
    g.restore();
  }

  function annotations(g,p,raw,op) {
    // Give key aliases priority. Leader lines keep labels off adjacent cars.
    const placed=[];
    const obstacles=[];
    for (const id of cars) {
      const pos=position(id,raw,op);
      if(!pos)continue;
      const [x,y,t]=pos, [l,w]=data.actors[id].size;
      const c=Math.abs(Math.cos(t)),s=Math.abs(Math.sin(t));
      obstacles.push([p.px(x),p.py(y),(w*c+l*s)*p.s/2,(l*c+w*s)*p.s/2]);
    }
    const ids=p.small?["ego","a9","a3"]:always;
    for(const id of ids){
      const pos=position(id,raw,op);
      if(!pos)continue;
      const u=p.px(pos[0]),v=p.py(pos[1]);
      if(u<p.left || u>p.right || v<TOP || v>BOTTOM)continue;
      const key=["ego","a9","a3"].includes(id);
      const size=p.small?20:key?25:21, h=size+7;
      const w=id==="ego"?size*2+12:id.length===3?size*1.85+12:size*1.35+12;
      const sign=pos[0]>1.5 ? 1:-1;
      const anchor=sign*(data.actors[id].size[1]*p.s*.51+2);
      for (const step of [0,-1,1,-2,2]) {
        const x=u+anchor+sign*((p.small?13:23)+w/2);
        const y=Math.min(BOTTOM-h/2-4,Math.max(TOP+h/2+4,v+step*(h+3)));
        if (x-w/2<p.left+2 || x+w/2>p.right-2 ||
          [...placed,...obstacles].some(([a,b,r,t])=>Math.abs(x-a)<r+w/2+2 && Math.abs(y-b)<t+h/2+1)) continue;
        const col=key?color(id):"#c3d6e8";
        line(g,u+anchor,v,x-sign*w/2,y,col,1.6);
        shape(g,x-w/2,y-h/2,w,h,6,"#091421ee",col+"69");
        label(g,nameOf(id),x,y,size,col,"center");
        placed.push([x,y,w/2,h/2]);break;
      }
    }
  }
  function view(g,p,focus,raw,op) {
    g.save();g.beginPath();g.rect(p.left,TOP,p.right-p.left,BOTTOM-TOP);g.clip();
    g.drawImage(backdrop(p),0,0);
    if(p.small){
      const y1=p.py(focus.y+(BOTTOM-TOP)/(2*focus.s));
      const y2=y1+(BOTTOM-TOP)*p.s/focus.s;
      g.fillStyle="#88bfdc16";g.fillRect(p.left,y1,p.right-p.left,y2-y1);
      for(const y of [y1,y2])line(g,p.left,y,p.right,y,"#87abcd91",1.5);
    }
    for(const id of ["a3","a9","ego"]){
      trail(g,p,id,raw,op,false);trail(g,p,id,raw,op,true);
    }
    for(const id of people){
      const pt=position(id,raw,op);
      if(!pt)continue;
      g.beginPath();g.arc(p.px(pt[0]),p.py(pt[1]),p.small?2.5:4.5,0,2*Math.PI);
      g.fillStyle="#dcbae8";g.fill();
    }
    for(const id of cars) {
      const pt=position(id,raw,op);
      if(pt)car(g,p,id,pt);
    }
    if(!p.small && op && op.kind!=="delete" && Math.abs(op.rows[raw][2])>.01)
      car(g,p,op.target,position(op.target,raw,null),true);
    annotations(g,p,raw,op);
    g.restore();
  }

  function scale(g,x,meters,p){
    const end=x+meters*p.s;
    line(g,x,455,end,455,dim,2);
    for(const dx of [x,end])line(g,dx,449,dx,461,dim,2);
    label(g,meters+" m",end+10,455,21,dim);
  }
  function deltaText(plan,d,edited){
    if(plan.kind==="delete") return nameOf(plan.target)+(edited?" 已移除":" 在场");
    const id=nameOf(plan.target);
    const direction=plan.kind==="lateral"?(d<0?"左移":"右移"):(d<0?"后移":"前移");
    const axis=plan.kind==="lateral"?"横移":"纵移";
    return id+" "+(Math.abs(d)<.005?axis:direction)+" "+Math.abs(d).toFixed(2)+" m";
  }
  window.drawSceneBev=function(canvas,caseId,raw,edited){
    const plan=data?.cases?.[caseId];
    if (!plan || !Number.isInteger(raw) || raw<0 || raw>=199 || typeof edited!=="boolean")
      throw Error("Missing scene-065 BEV state: "+caseId+"/"+raw);
    if(canvas.width!==W)canvas.width=W;
    if(canvas.height!==H)canvas.height=H;
    const g=canvas.getContext("2d");
    const op=edited?plan:null, d=edited?plan.rows[raw][2]:0;
    const gap=edited?plan.rows[raw][3]:data.gap[raw];
    const detail=plan.kind==="lateral"?side:plan.kind==="delete"?deletion:plan.target==="a9"?creep:stop;
    g.save();g.setTransform(1,0,0,1,0,0);g.globalAlpha=1;g.setLineDash([]);
    g.fillStyle="#0a1420";g.fillRect(0,0,W,H);
    view(g,full,detail,raw,op);view(g,detail,detail,raw,op);
    line(g,DIV,0,DIV,H,"#385065",2);
    line(g,0,TOP,W,TOP,"#34495f");line(g,0,BOTTOM,W,BOTTOM,"#34495f");
    label(g,"↑  全程轨迹",20,28,25,text);
    label(g,deltaText(plan,d,edited),DIV+20,28,26,edited?color(plan.target):text);
    label(g,"前车净距 "+gap.toFixed(2)+" m",W-20,28,23,text,"right",500);
    scale(g,20,10,full);scale(g,W-145,5,detail);
    line(g,DIV+20,455,DIV+57,455,mint,4);label(g,"已行驶",DIV+68,455,21,dim);
    g.setLineDash([8,5]);line(g,DIV+160,455,DIV+200,455,mint,4);g.setLineDash([]);
    label(g,"后续",DIV+211,455,21,dim);
    if(edited && plan.kind!=="delete" && Math.abs(d)>.01){
      g.setLineDash([3,3]);shape(g,DIV+292,445,15,21,3,null,text,1.5);g.setLineDash([]);
      label(g,"原位",DIV+317,455,21,dim);
    }
    g.restore();
    return canvas;
  };
})();
