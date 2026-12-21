"use strict";
(() => {
  const data = window.qstudyData;
  if (!data || data.forwards !== 73) return;
  const el = id => document.getElementById(id);
  el("qstudy").hidden = false;
  const {vad,sd,short} = data.cpu;
  const full = vad.rows["75"];
  const names = {native_front:"原生 35K", clean:"清理后 35K", qwen:"35K + Qwen", actual:"原 ReCam",
    last:"Qwen + ReCam · 1 帧", nine:"Qwen + ReCam · 9 帧"};
  const arms = ["clean","qwen","actual","last","nine"];
  const rows = [
    ["UniAD · 完整历史", data.gpu_archive.uniad],["VAD · 完整历史", full],
    ["VAD · 短历史", short.rows["75"]], ["SparseDrive · 完整历史",sd.rows["75"]]
  ];
  const num = (v,n=3) => Number.isFinite(v) ? v.toFixed(n) : "—";
  const table = (id, columns, matrix) => {
    el(id).innerHTML = "<table><thead><tr>"+columns.map(c=>"<th>"+c+"</th>").join("")+
      "</tr></thead><tbody>"+matrix.map(r=>"<tr>"+r.map(c=>"<td>"+c+"</td>").join("")+"</tr>").join("")+"</tbody></table>";
  };
  function segments(id,opts,initial,draw){
    const root = el(id);
    for (const [key,name] of Object.entries(opts)){
      const b = document.createElement("button");
      b.textContent = name;
      b.onclick = () => {
        for (const x of root.children) x.setAttribute("aria-pressed", String(x===b));
        draw(key);
      };
      root.appendChild(b);
      if (key===initial) b.click();
      else b.setAttribute("aria-pressed","false");
    }
  }
  const values = (x,k) => {
    const s = k==="score" ? num(x.score,4) : k==="error_m" ? num(x.error_m) : num(x.first_delta_m*100,2);
    return '<span class="'+(x.hit?"ok":"no")+'">'+s+" "+(x.hit?"✓":"×")+"</span>";
  };
  el("q-finding").textContent = "完整历史下，直接 Qwen 让 VAD 从 "+num(full.clean.score,4)+" 降到 "+num(full.qwen.score,4)+
    "，九帧引导 ReCam 升到 "+num(full.nine.score,4)+"，仍低于 0.30。UniAD 五组均未输出 a17，SparseDrive 五组均匹配 ID 7。";
  el("q-count").textContent = "UniAD 归档 GPU　·　VAD / SparseDrive 新增 "+data.forwards+" 次 CPU 前向";
  const notes = {
    score:"✓ 表示最终匹配，× 表示未匹配。UniAD 显示 ID 0 过滤前分数，输出门限 0.35。其余模型按 0.30 评分。",
    error_m:"候选框中心与 a17 真值的平面距离，单位为米。分数偏低的框仍可测量中心误差。",
    first_delta_m:"相对同一行原 ReCam 规划首点的平面位移，单位为厘米。所有分支都沿原轨继续回放，未执行新动作。"
  };
  segments("q-metrics",{score:"候选分数",error_m:"中心误差 · 米",first_delta_m:"规划首点变化 · 厘米"},"score",k=>{
    table("q-matrix", ["模型与历史",...arms.map(x=>names[x])],
      rows.map(([label,d])=>[label,...arms.map(a=>values(d[a],k))]));
    el("q-note").textContent = notes[k];
  });
  const pairs = {
    direct:["clean","qwen","先对齐固定外观参考，再在 a17 可见范围内合成。"],
    effect:["qwen","last","两组使用同一张 raw075 Qwen 合成图。右图将它作为当前帧的 ReCam 源图。"],
    one:["actual","last","仅将最后 1 帧的源图改成 Qwen。"],
    nine:["actual","nine","连续 9 帧由 Qwen 提供源图。"],
    temporal:["last","nine","固定 raw075 源图，只改变之前 8 帧的引导。"],
    road:["native_front","clean","清理 a17 原位的路面残影。"]
  };
  segments("q-switch",{direct:"直接 Qwen",effect:"加入 ReCam",one:"1 帧引导",nine:"9 帧引导",temporal:"1 帧与 9 帧",road:"检查路面"},"direct",key=>{
    const figures=el("q-frames");
    figures.replaceChildren();
    const [a,b,caption]=pairs[key];
    for(const k of [a,b]){
      const fig=document.createElement("figure"), image=document.createElement("img"), legend=document.createElement("figcaption");
      image.alt=legend.textContent="raw075　"+names[k];
      image.onload=()=>{image.tabIndex=0;};
      image.onerror=()=>{ image.hidden=true; legend.textContent=names[k]+" · 抽帧保存在本机"; };
      image.src="media/qstudy/"+k+".png";
      image.onclick=()=>{const box=el("zoom"); box.querySelector("img").src=image.src;box.querySelector("span").textContent=image.alt;box.showModal();};
      image.onkeydown=e=>{if(e.key==="Enter") image.click();};
      fig.append(image,legend);
      figures.appendChild(fig);
    }
    const p = data.pixels[b];
    const suffix = a==="actual" ? "与原 ReCam 相比，车身内 / 外像素平均绝对差为 "+num(p.delta_recam_mae,2)+" / "+num(p.outside_delta_mae,2)+"（0–255）。" : "";
    el("q-pixels").textContent=caption+suffix;
  });
  const ticks=["60","70","75","80","95"];
  const head=["native_front","clean","qwen","actual"];
  table("q-multi",["时刻",...head.map(k=>names[k])],ticks.map(t=>["raw"+t.padStart(3,"0"),...head.map(k=>{
    const x=sd.rows[t][k];
    return values(x,"score")+(x.hit&&x.id!=null?" · ID "+x.id:"");
  })]));
  const count=k=>ticks.filter(t=>sd.rows[t][k].hit).length;
  const mean=(k,v)=>num(ticks.reduce((n,t)=>n+sd.rows[t][k][v],0)/ticks.length,3);
  el("q-sd").textContent="清理后 35K 匹配 "+count("clean")+"/5，直接 Qwen 匹配 "+count("qwen")+"/5。平均分数从 "+mean("clean","score")+" 变为 "+mean("qwen","score")+"，平均中心误差从 "+mean("clean","error_m")+" 米变为 "+mean("qwen","error_m")+" 米。每次只替换当前时刻。";
  table("q-repeats",["同一历史","清理后 35K","原 ReCam","9 帧引导"],["vad","sd"].flatMap(m=>[
    [(m==="sd"?"SparseDrive":"VAD")+" · 归档 GPU",...["clean","actual","nine"].map(k=>values(data.gpu_archive[m][k],"score"))],
    [(m==="sd"?"SparseDrive":"VAD")+" · 本次 CPU",...["clean","actual","nine"].map(k=>values(data.cpu[m].rows["75"][k],"score"))]
  ]));
})();
