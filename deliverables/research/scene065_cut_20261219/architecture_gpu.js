"use strict";
(() => {
  const data = window.gpuStudy;
  const result = document.getElementById("gpu-diagnostics");
  if (!data || !result) return;
  result.hidden = false;
  const status = document.getElementById("gpu-status");
  status.hidden = false;
  const evaluated = data.forwards + (data.roi?.forwards || 0);
  status.textContent = data.complete
    ? "GPU 固定回放 · " + evaluated + " 次模型前向已核验"
    : "GPU 阶段快照 · 已核验 " + evaluated + " 次模型前向";
  const models = {uniad: "UniAD", vad: "VAD", sd: "SparseDrive"};
  const times = [60, 70, 75, 85];
  const raw = frame => "raw" + String(frame).padStart(3, "0");
  const value = (number, precision = 3) => Number.isFinite(number) ? number.toFixed(precision) : "—";
  const fmtMeter = number => Number.isFinite(number) ? value(number, 2) + " m" : "—";

  function table(target, headers, rows) {
    const element = document.createElement("table");
    const header = element.createTHead().insertRow();
    for (const label of headers) {
      const cell = document.createElement("th");
      cell.scope = "col";
      cell.textContent = label;
      header.append(cell);
    }
    const body = element.createTBody();
    for (const row of rows) {
      const tr = body.insertRow();
      for (const label of row) tr.insertCell().textContent = label;
    }
    target.replaceChildren(element);
  }

  function choices(target, options, initial, callback) {
    const buttons = new Map();
    function select(key) {
      for (const [id, button] of buttons) button.setAttribute("aria-pressed", String(id === key));
      callback(key);
    }
    for (const [key, label] of options) {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = label;
      button.addEventListener("click", () => select(key));
      buttons.set(key, button);
      target.append(button);
    }
    select(initial);
  }

  function estimate(match, model) {
    if (!match) return "—";
    const query = model === "uniad" ? match.query : null;
    const candidate = query && query.within ? query : match;
    const status = match.hit ? "匹配" : match.within ? "低分" : "缺失";
    const pre = candidate === query ? " · 门控前" : "";
    return [value(candidate.score), fmtMeter(candidate.error_m), status + pre].join(" / ");
  }

  const panel = result.querySelector("#gpu-image");
  const frameTabs = panel.querySelector(".seg");
  if (Object.keys(data.image || {}).length) {
    panel.hidden = false;
    choices(frameTabs, times.map(frame => [frame, raw(frame)]), 75, frame => {
      const variants = [
        ["warm", "actual", "原图 · 完整历史"], ["warm", "detail", "细节微扰"],
        ["warm", "sham", "随机相位"], ["warm", "tone", "低频微扰"],
        ["warm", "clean", "路面清理 35K"], ["warm", "nine", "Qwen 引导 ReCam"],
        ["cold", "actual", "原图 · 清空历史"], ["split", "actual", "分开当前与历史参考坐标"],
        ["without_bev", "actual", "断开历史 BEV"], ["without_bev_split", "actual", "断开历史并重置参考坐标"]
      ];
      const current = Object.fromEntries(Object.entries(data.image).map(([model, observed]) => [
        model, Object.fromEntries(observed.filter(row => row.raw === frame).map(row => [row.mode + "/" + row.name, row.a17]))
      ]));
      const rows = [];
      for (const [mode, variant, title] of variants) {
        const key = mode + "/" + variant;
        if (Object.values(current).some(items => items[key])) {
          rows.push([title, ...Object.keys(models).map(model => estimate(current[model]?.[key], model))]);
        }
      }
      if (frame === 75 && Object.keys(data.prefix || {}).length) {
        const shortened = ["短历史原图", ...Object.keys(models).map(model => {
          const row = data.prefix[model]?.find(item => item.mode === "warm" && item.name === "actual");
          return estimate(row?.a17, model);
        })];
        rows.splice(1, 0, shortened);
      }
      table(panel.querySelector(".over"), ["当前帧干预", ...Object.values(models)], rows);
    });
  }
  const roi = data.roi;
  const roiPanel = result.querySelector("#gpu-roi");
  if (roi?.models) {
    roiPanel.hidden = false;
    roiPanel.querySelector("p").textContent = "三组独立相位扰动匹配原细节的局部强度。车框只用于评分。车框内外及全图的 RMS 最大相对偏差 " +
      value(100 * roi.max_relative_rms_error, 2) + "%。相同历史下比较分数及最终匹配。";
    choices(roiPanel.querySelector(".seg"), roi.raw.map(frame => [frame, raw(frame)]), 75, frame => {
      const variations = [
        ["actual", "原图"], ["detail", "原始细节微扰"], ["sham", "原随机相位"],
        ["local0", "匹配局部强度 · 1"], ["local1", "匹配局部强度 · 2"], ["local2", "匹配局部强度 · 3"]
      ];
      const rows = variations.map(([arm, title]) => [
        title, value(roi.rms[frame][arm], 2), ...Object.keys(models).map(model => {
          const r = roi.models[model].frames[frame][arm];
          return [r.candidate_within ? value(r.local) : "—", fmtMeter(r.candidate_error_m), r.hit ? "匹配" : "未匹配"].join(" / ");
        })
      ]);
      table(roiPanel.querySelector(".over"), ["扰动", "车框内 RMS / 255", ...Object.values(models)], rows);
    });
  }

  const paired = result.querySelector("#gpu-natural");
  const sameFrameCases = (data.real?.samples || []).filter(row => row.visible && Object.values(row.model).some(
    modelsAtFrame => modelsAtFrame.real && modelsAtFrame.switch && modelsAtFrame.native
  ));
  if (sameFrameCases.length) {
    paired.hidden = false;
    choices(paired.querySelector(".seg"), Object.entries(models), "uniad", model => {
      const summaries = data.real.models?.[model];
      const rowOrder = ["a17", "a3", "a9"];
      const inputs = ["real", "switch", "native"];
      const rows = rowOrder.map(alias => {
        const matches = sameFrameCases.filter(row => row.target === alias && inputs.every(arm => row.model[model]?.[arm]));
        return [alias, matches.length, ...inputs.map(arm => matches.filter(row => row.model[model][arm].hit).length)];
      });
      table(paired.querySelector(".over"), ["车辆", "同帧配对数", "实拍", "仅换当前帧", "整段 35K"], rows);
      const controlFrames = summaries?.center_control.raw || [89, 90, 94, 95, 99];
      const naturalNear = (data.real.samples || []).filter(row => row.visible && row.target === "a9" &&
        controlFrames.includes(row.raw) && row.model[model]?.real && row.model[model]?.native);
      table(paired.querySelector(".closest"), ["a9 同车道对照", "中心前距", "实拍", "整段 35K"], naturalNear.map(row => [
        raw(row.raw), fmtMeter(row.xy_m[1]), estimate(row.model[model].real, model), estimate(row.model[model].native, model)
      ]));
      const bins = summaries?.bins || [];
      table(paired.querySelector(".bins"), ["车辆", "中心前距 m", "实拍匹配", "35K 匹配", "实拍无框 / 超距 / 低分", "35K 无框 / 超距 / 低分"],
        bins.filter(row => row.n > 0).map(row => [
          row.target, row.bin, row.real + " / " + row.n, row.native + " / " + row.n,
          [row.missing_real, row.far_real, row.low_real].join(" / "),
          [row.missing_native, row.far_native, row.low_native].join(" / ")
        ]));
    });
  }
  if (data.summary?.models?.sd?.range && window.renderGpuRange) {
    const distancePanel = result.querySelector("#gpu-distance");
    distancePanel.hidden = false;
    window.renderGpuRange(distancePanel.querySelector("#rangePlot"), data);
  }
})();
